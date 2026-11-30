import asyncio
import threading
from asyncio import iscoroutine, run_coroutine_threadsafe
from collections.abc import Callable
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from types import TracebackType
from typing import Any, Self

from pyee.base import EventEmitter, PyeeError

__all__ = ["ExecutorEventEmitter"]


class ExecutorEventEmitter(EventEmitter):
    """An event emitter class which runs handlers in a `concurrent.futures`
    executor.

    By default, this class creates a default `ThreadPoolExecutor`, but
    a custom executor may also be passed in explicitly to, for instance,
    use a `ProcessPoolExecutor` instead.

    This class runs all emitted events on the configured executor. Errors
    captured by the resulting Future are automatically emitted on the
    `error` event. This is unlike the EventEmitter, which have no error
    handling.

    The underlying executor may be shut down by calling the `shutdown`
    method. Alternately you can treat the event emitter as a context manager:

    ```py
    with ExecutorEventEmitter() as ee:
        # Underlying executor open

        @ee.on('data')
        def handler(data):
            print(data)

        ee.emit('event')

    # Underlying executor closed
    ```

    Since the function call is scheduled on an executor, emit is always
    non-blocking.

    No effort is made to ensure thread safety, beyond using an executor.

    Args:
        executor: Executor that runs handlers. `None` creates a
            `ThreadPoolExecutor`.
    """

    def __init__(self: Self, executor: Executor | None = None) -> None:
        super().__init__()
        if executor is not None:
            self._executor: Executor = executor
        else:
            self._executor = ThreadPoolExecutor()
        self._coro_loop: asyncio.AbstractEventLoop | None = None
        self._coro_thread: threading.Thread | None = None
        self._coro_loop_lock = threading.Lock()

    def _get_coro_loop(self: Self) -> asyncio.AbstractEventLoop:
        """Return the dedicated loop that drives coroutine handlers.

        The loop runs on its own thread so coroutine handlers are actually
        awaited instead of being created and abandoned in the pool.
        """
        with self._coro_loop_lock:
            if self._coro_loop is None or self._coro_loop.is_closed():
                loop = asyncio.new_event_loop()
                ready = threading.Event()

                def run_loop() -> None:
                    asyncio.set_event_loop(loop)
                    ready.set()
                    loop.run_forever()

                thread = threading.Thread(
                    target=run_loop,
                    name="pyee-executor-event-loop",
                    daemon=True,
                )
                thread.start()
                ready.wait()
                self._coro_loop = loop
                self._coro_thread = thread
            return self._coro_loop

    def _handle_failure(self: Self, exc: Exception) -> None:
        """Forward synchronous handler failures onto the `error` event."""
        self.emit("error", exc)

    def _emit_handle_potential_error(self: Self, event: str, error: Any) -> None:
        if event == "error":
            if not isinstance(error, Exception):
                error = PyeeError(f"Uncaught, unspecified 'error' event: {error}")
            # No one is listening for errors; surface the failure through the
            # loop's exception hook rather than raising inside a pool thread.
            self._get_coro_loop().call_exception_handler(
                {"message": "Unhandled error event", "exception": error}
            )
        else:
            super()._emit_handle_potential_error(event, error)

    def _emit_run(
        self: Self,
        f: Callable,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        def run() -> Any:
            result = f(*args, **kwargs)
            if iscoroutine(result):
                loop = self._get_coro_loop()
                return run_coroutine_threadsafe(result, loop).result()
            return result

        future: Future = self._executor.submit(run)

        @future.add_done_callback
        def _callback(f: Future) -> None:
            if f.cancelled():
                return
            exc: BaseException | None = f.exception()
            if isinstance(exc, Exception):
                self.emit("error", exc)
            elif exc is not None:
                raise exc

    def shutdown(self: Self, wait: bool = True) -> None:
        """Call `shutdown` on the internal executor.

        Args:
            wait: Passed through to `Executor.shutdown`. `True` waits until
                queued work finishes. Defaults to `True`.
        """

        self._executor.shutdown(wait=wait)
        with self._coro_loop_lock:
            if self._coro_loop is not None and not self._coro_loop.is_closed():
                loop = self._coro_loop
                thread = self._coro_thread
                self._coro_loop = None
                self._coro_thread = None
                stopped = threading.Event()

                def stop_loop() -> None:
                    loop.stop()
                    stopped.set()

                loop.call_soon_threadsafe(stop_loop)
                # The loop only stops once its current callback settles, so
                # always join its thread before closing (and leaking) it.
                stopped.wait()
                if thread is not None:
                    thread.join()
                loop.close()

    def __enter__(self: Self) -> Self:
        return self

    def __exit__(
        self: Self,
        type: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        self.shutdown()
        return None
