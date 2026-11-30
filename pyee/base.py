from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from threading import Lock
from typing import (
    Any,
    Self,
    overload,
)


class PyeeException(Exception):
    """An exception internal to pyee. Deprecated in favor of PyeeError."""


class PyeeError(PyeeException):
    """An error internal to pyee."""


class HandlerState(Enum):
    """The lifecycle state of a registered handler."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"


class Handler:
    """Wraps a user callback together with its lifecycle state.

    A handler starts `PENDING`. When an emission claims it, it becomes
    `RUNNING`, and once the call settles it becomes `DONE`. State
    transitions only happen while the emitter lock is held, so claiming a
    handler is atomic across threads: of two concurrent emissions, exactly
    one wins the claim. `once` handlers additionally remove themselves once
    settled, after the wrapped function has actually run.
    """

    def __init__(
        self: Self,
        f: Callable,
        once: bool = False,
        state: HandlerState = HandlerState.PENDING,
    ) -> None:
        self.f: Callable = f
        self.once: bool = once
        self.state: HandlerState = state

    def claim(self: Self) -> bool:
        """Atomically move a `PENDING` handler into `RUNNING`.

        Returns `True` when the caller won the claim and must run the
        handler, otherwise `False`.
        """
        if self.state is HandlerState.PENDING:
            self.state = HandlerState.RUNNING
            return True
        return False

    def complete(self: Self) -> None:
        """Mark the handler settled after its callback has run."""
        self.state = HandlerState.DONE


@dataclass
class EmitResult:
    """Outcome of settling one emission.

    Truthy when the event had at least one subscriber, matching the
    historical boolean return of `emit`. The two flags separate "nobody was
    listening" from "listeners existed but some never finished".
    """

    subscribed: bool = False
    completed: bool = True

    def __bool__(self: Self) -> bool:
        return self.subscribed


class EventEmitter:
    """The base event emitter class. All other event emitters inherit from
    this class.

    Most events are registered with an emitter via the `on` and `once`
    methods, and fired with the `emit` method. However, pyee event emitters
    have two *special* events:

    - `new_listener`: Fires whenever a new listener is created. Listeners for
      this event do not fire upon their own creation.

    - `error`: When emitted raises an Exception by default, behavior can be
      overridden by attaching callback to the event.

      For example:

    ```py
    @ee.on('error')
    def on_error(message):
        logging.err(message)

    ee.emit('error', Exception('something blew up'))
    ```

    All callbacks are handled in a synchronous, blocking manner. As in node.js,
    raised exceptions are not automatically handled for you---you must catch
    your own exceptions, and treat them accordingly.
    """

    def __init__(self: Self) -> None:
        self._events: dict[
            str,
            OrderedDict[Callable, Handler],
        ] = {}
        self._lock: Lock = Lock()

    def __getstate__(self: Self) -> Mapping[str, Any]:
        state = self.__dict__.copy()
        del state["_lock"]
        return state

    def __setstate__(self: Self, state: Mapping[str, Any]) -> None:
        self.__dict__.update(state)
        self._lock = Lock()

    @overload
    def on[Handler: Callable](
        self: Self, event: str
    ) -> Callable[[Handler], Handler]: ...
    @overload
    def on[Handler: Callable](self: Self, event: str, f: Handler) -> Handler: ...

    def on[Handler: Callable](
        self: Self, event: str, f: Handler | None = None
    ) -> Handler | Callable[[Handler], Handler]:
        """Registers the function `f` to the event name `event`, if provided.

        If `f` isn't provided, this method calls `EventEmitter#listens_to`, and
        otherwise calls `EventEmitter#add_listener`. In other words, you may either
        use it as a decorator:

        ```py
        @ee.on('data')
        def data_handler(data):
            print(data)
        ```

        Or directly:

        ```py
        ee.on('data', data_handler)
        ```

        In both the decorated and undecorated forms, the event handler is
        returned. The upshot of this is that you can call decorated handlers
        directly, as well as use them in remove_listener calls.

        Note that this method's return type is a union type. If you are using
        mypy or pyright, you will probably want to use either
        `EventEmitter#listens_to` or `EventEmitter#add_listener`.

        Args:
            event: Event name to listen for.
            f: Handler to register. Omit `f` to use this method as a
                decorator.

        Returns:
            The handler `f` when it is given. When `f` is omitted, a
                decorator that registers the decorated function and returns
                it.
        """
        if f is None:
            return self.listens_to(event)
        else:
            return self.add_listener(event, f)

    def listens_to[Handler: Callable](
        self: Self, event: str
    ) -> Callable[[Handler], Handler]:
        """Returns a decorator which will register the decorated function to
        the event name `event`:

        ```py
        @ee.listens_to("event")
        def data_handler(data):
            print(data)
        ```

        By only supporting the decorator use case, this method has improved
        type safety over `EventEmitter#on`.

        Args:
            event: Event name the decorated function listens for.

        Returns:
            A decorator that registers the decorated function for `event`
                and returns that function.
        """

        def on(f: Handler) -> Handler:
            self._add_event_handler(event, f, f)
            return f

        return on

    def add_listener[Handler: Callable](self: Self, event: str, f: Handler) -> Handler:
        """Register the function `f` to the event name `event`:

        ```
        def data_handler(data):
            print(data)

        h = ee.add_listener("event", data_handler)
        ```

        By not supporting the decorator use case, this method has improved
        type safety over `EventEmitter#on`.

        Args:
            event: Event name to listen for.
            f: Handler to register.

        Returns:
            The handler `f`.
        """
        self._add_event_handler(event, f, f)
        return f

    def _add_event_handler(
        self: Self,
        event: str,
        k: Callable,
        v: Callable,
        once: bool = False,
    ) -> None:
        # Fire 'new_listener' *before* adding the new listener!
        self.emit("new_listener", event, k)

        with self._lock:
            if event not in self._events:
                self._events[event] = OrderedDict()
            self._events[event][k] = Handler(v, once=once)

    def _emit_run(
        self: Self,
        f: Callable,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        f(*args, **kwargs)

    def event_names(self: Self) -> set[str]:
        """Get a set of events that this emitter is listening to.

        Returns:
            A set of event names that currently have listeners.
        """
        return set(self._events.keys())

    def _emit_handle_potential_error(self: Self, event: str, error: Any) -> None:
        if event == "error":
            if isinstance(error, Exception):
                raise error
            else:
                raise PyeeError(f"Uncaught, unspecified 'error' event: {error}")

    def _handle_failure(self: Self, exc: Exception) -> None:
        """Deal with a handler that raised while an event was being settled.

        The base emitter preserves Node.js behavior and re-raises; emitters
        that manage their own execution (asyncio, executor) override this to
        route the failure onto the `error` event instead.
        """
        raise exc

    def _call_handlers(
        self: Self,
        event: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> EmitResult:
        result = EmitResult()
        with self._lock:
            handlers = list(self._events.get(event, OrderedDict()).values())

        result.subscribed = bool(handlers)

        failure: Exception | None = None
        for handler in handlers:
            if handler.once:
                with self._lock:
                    claimed = handler.claim()
                if not claimed:
                    # Another emission already owns this `once` handler, so
                    # it is never settled by this emission.
                    result.completed = False
                    continue

            try:
                self._emit_run(handler.f, args, kwargs)
            except Exception as exc:  # noqa: BLE001
                result.completed = False
                if failure is None:
                    failure = exc
            finally:
                with self._lock:
                    if handler.once:
                        handler.complete()
                        self._remove_listener(event, handler.f)

        if failure is not None:
            self._handle_failure(failure)

        return result

    def emit(
        self: Self,
        event: str,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """Emit `event`, passing `*args` and `**kwargs` to each attached
        function. Returns `True` if any functions are attached to `event`;
        otherwise returns `False`.

        Example:

        ```py
        ee.emit('data', '00101001')
        ```

        Assuming `data` is an attached function, this will call
        `data('00101001')'`.

        Args:
            event: Event name to emit.
            args: Positional arguments passed to each handler.
            kwargs: Keyword arguments passed to each handler.

        Returns:
            `True` if any handlers are attached to `event`, otherwise
                `False`.

        Raises:
            Exception: When `event` is `"error"` and no handlers are
                attached, the first positional argument is raised if it is
                an `Exception`.
            PyeeError: When `event` is `"error"`, no handlers are attached,
                and the first positional argument is missing or is not an
                `Exception`.
        """
        result = self._call_handlers(event, args, kwargs)

        if not result.subscribed:
            self._emit_handle_potential_error(event, args[0] if args else None)

        return result.subscribed

    def once(
        self: Self,
        event: str,
        f: Callable | None = None,
    ) -> Callable:
        """The same as `ee.on`, except that the listener is automatically
        removed after being called.

        Args:
            event: Event name to listen for once.
            f: Handler to register. Omit `f` to use this method as a
                decorator.

        Returns:
            The handler `f` when it is given. When `f` is omitted, a
                decorator that registers the decorated function and returns
                it.
        """

        def _register(f: Callable) -> Callable:
            self._add_event_handler(event, f, f, once=True)
            return f

        if f is None:
            return _register
        else:
            return _register(f)

    def _remove_listener(self: Self, event: str, f: Callable) -> None:
        """Naked unprotected removal."""
        if event in self._events:
            self._events[event].pop(f, None)
            if not self._events[event]:
                del self._events[event]

    def remove_listener(self: Self, event: str, f: Callable) -> None:
        """Removes the function `f` from `event`.
        If `f` is not registered to `event`, this has no effect.

        Args:
            event: Event name to remove `f` from.
            f: Handler to remove. Has no effect when `f` is not registered
                for `event`.
        """
        with self._lock:
            self._remove_listener(event, f)

    def remove_all_listeners(self: Self, event: str | None = None) -> None:
        """Remove all listeners attached to `event`.
        If `event` is `None`, remove all listeners on all events.

        Args:
            event: Event whose listeners are removed. `None` removes
                listeners for every event.
        """
        with self._lock:
            if event is not None:
                if event in self._events:
                    del self._events[event]
            else:
                self._events = {}

    def listeners(self: Self, event: str) -> list[Callable]:
        """Returns a list of all listeners registered to the `event`.

        Args:
            event: Event name.

        Returns:
            Handlers registered for `event`, in the order they were added.
        """
        return list(self._events.get(event, OrderedDict()).keys())
