from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread
from time import sleep
from unittest.mock import Mock

from pytest import LogCaptureFixture, mark, raises

from pyee.executor import ExecutorEventEmitter


class PyeeTestError(Exception):
    pass


def test_executor_emit():
    """Test that ExecutorEventEmitters can emit events."""
    with ExecutorEventEmitter() as ee:
        should_call = Mock()

        @ee.on("event")
        def event_handler():
            should_call(True)

        ee.emit("event")
        sleep(0.1)

        should_call.assert_called_once()


def test_executor_once():
    """Test that ExecutorEventEmitters also emit events for once."""
    with ExecutorEventEmitter() as ee:
        should_call = Mock()

        @ee.once("event")
        def event_handler():
            should_call(True)

        ee.emit("event")
        sleep(0.1)

        should_call.assert_called_once()


def test_executor_error():
    """Test that ExecutorEventEmitters handle errors."""
    with ExecutorEventEmitter() as ee:
        should_call = Mock()

        @ee.on("event")
        def event_handler():
            raise PyeeTestError()

        @ee.on("error")
        def handle_error(e):
            should_call(e)

        ee.emit("event")

        sleep(0.1)

        should_call.assert_called_once()


def test_executor_canceled_future(caplog: LogCaptureFixture) -> None:
    """Canceling a queued handler should not log a callback failure."""
    started = Event()
    release = Event()
    should_not_call = Mock()
    should_not_error = Mock()
    executor = ThreadPoolExecutor(max_workers=1)

    def block_worker() -> None:
        started.set()
        release.wait()

    try:
        executor.submit(block_worker)
        assert started.wait(timeout=5)

        ee = ExecutorEventEmitter(executor)
        ee.on("event", should_not_call)
        ee.on("error", should_not_error)
        assert ee.emit("event")

        executor.shutdown(wait=False, cancel_futures=True)
    finally:
        release.set()
        executor.shutdown(wait=True)

    should_not_call.assert_not_called()
    should_not_error.assert_not_called()
    assert not caplog.records


class FalseValuedExecutor(ThreadPoolExecutor):
    def __bool__(self) -> bool:
        return False


class EmptyExecutor(ThreadPoolExecutor):
    def __len__(self) -> int:
        return 0


class UntestableExecutor(ThreadPoolExecutor):
    def __bool__(self) -> bool:
        raise AssertionError("Executor truth value should not be tested")


@mark.parametrize(
    "executor_type", [FalseValuedExecutor, EmptyExecutor, UntestableExecutor]
)
def test_executor_preserves_supplied_executor(executor_type) -> None:
    executor = executor_type(max_workers=1)
    called = Event()
    try:
        with ExecutorEventEmitter(executor) as ee:
            assert ee._executor is executor
            ee.on("event", called.set)
            assert ee.emit("event")
            assert called.wait(timeout=5)
        with raises(RuntimeError):
            executor.submit(called.set)
    finally:
        executor.shutdown(wait=True)


def test_executor_awaits_coroutine_handlers() -> None:
    """Coroutine handlers are driven to completion rather than abandoned."""
    with ExecutorEventEmitter() as ee:
        done = Event()

        @ee.on("event")
        async def coro_handler(value: int) -> None:
            assert value == 42
            done.set()

        ee.emit("event", 42)

        assert done.wait(timeout=5)


def test_executor_coroutine_errors_are_emitted() -> None:
    """Exceptions from awaited coroutines reach the `error` event."""
    with ExecutorEventEmitter() as ee:
        got_error = Event()

        @ee.on("event")
        async def boom() -> None:
            raise PyeeTestError("coro failed")

        @ee.on("error")
        def on_error(exc: Exception) -> None:
            assert isinstance(exc, PyeeTestError)
            got_error.set()

        ee.emit("event")

        assert got_error.wait(timeout=5)


def test_executor_once_runs_exactly_once_under_concurrency() -> None:
    """Concurrent emits run an executor `once` handler exactly once."""
    with ExecutorEventEmitter() as ee:
        ran = Event()
        barrier = Barrier(2)

        @ee.once("event")
        def once_handler() -> None:
            if ran.is_set():
                raise AssertionError("once handler ran twice")
            ran.set()

        def emit() -> None:
            barrier.wait()
            ee.emit("event")

        threads = [Thread(target=emit) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert ran.wait(timeout=5)
        sleep(0.1)
        assert ee.event_names() == set()
