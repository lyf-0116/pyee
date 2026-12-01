from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import wraps
from inspect import getattr_static
from typing import Any, cast

from pyee import EventEmitter

# Attribute storing the handlers collected for an evented class, including
# handlers inherited from evented bases and mixins.
_EVENTED_HANDLERS = "__pyee_evented_handlers__"

# Attribute recording which handlers an instance has already registered, so
# an inherited ``__init__`` chain does not attach the same listener twice.
_EVENTED_LISTENERS = "__pyee_evented_listeners__"


@dataclass
class Handler:
    """
    An event name and its associated method.
    """

    event: str
    method: Callable


class Handlers:
    """
    A collection of handlers. Handlers from all evented classes are collected by the
    `on` decorator, and are then taken in the `evented` decorator.

    """

    def __init__(self) -> None:
        self._handlers: list[Handler] = []

    def append(self, handler) -> None:
        self._handlers.append(handler)

    def __iter__(self) -> Iterator[Handler]:
        return iter(self._handlers)

    def reset(self):
        self._handlers = []

    @staticmethod
    def _method_ids(klass: type) -> set[int]:
        # Collect the identities of every method reachable from the class and
        # its bases. Walking the full ``__mro__`` means handlers declared on a
        # mixin or other base class are found, not only those in ``vars(cls)``.
        method_ids: set[int] = set()
        members: list[Any] = []
        for base in klass.__mro__:
            members.extend(vars(base).values())

        seen = set()
        while members:
            member = members.pop()
            if id(member) in seen:
                # This can happen when an alias or a cyclic ``__wrapped__``
                # link leads back to a member already inspected.
                continue

            seen.add(id(member))

            # @on may have received the function beneath a descriptor or a
            # functools.wraps wrapper. Inspect these links without binding
            # descriptors or executing user-defined attribute access.
            if isinstance(member, (staticmethod, classmethod)):
                members.append(member.__func__)

            wrapped = getattr_static(member, "__wrapped__", None)
            if wrapped is not None:
                members.append(wrapped)

            method_ids.add(id(member))

        return method_ids

    def take(self, klass: type) -> list[Handler]:
        """
        Collect pending handlers belonging to the specified class, remove them from
        pending handlers, and return them.
        """

        method_ids = self._method_ids(klass)
        handlers = []
        remaining = []

        # Only methods actually present on the class (or one of its bases) are
        # claimed. An alias defined by another class cannot steal a handler,
        # and handlers whose class has not been decorated yet stay pending.
        claimed: set[tuple[str, int]] = set()
        for handler in self._handlers:
            if id(handler.method) in method_ids:
                identity = (handler.event, id(handler.method))
                if identity in claimed:
                    # The same method may be reachable under several names or
                    # from several MRO entries; register it only once.
                    continue
                claimed.add(identity)
                handlers.append(handler)
            else:
                remaining.append(handler)

        self._handlers = remaining

        return handlers


HANDLERS = Handlers()


def on(event: str) -> Callable[[Callable], Callable]:
    """
    Register an event handler on an evented class. See the `evented` class
    decorator for a full example.

    Args:
        event: Event name the decorated method handles.

    Returns:
        A decorator that records the method for `evented` and returns the
            method unchanged.
    """

    def decorator(method: Callable) -> Callable:
        HANDLERS.append(Handler(event=event, method=method))
        return method

    return decorator


def _bind(self: Any, method: Any) -> Any:
    @wraps(method)
    def bound(*args, **kwargs) -> Any:
        return method(self, *args, **kwargs)

    return bound


def _collect_handlers(cls: type) -> list[Handler]:
    """Return every handler an instance of ``cls`` must register.

    Handlers already recorded on evented bases are inherited, and pending
    handlers declared anywhere along the MRO are claimed. The result is
    registered on the class so later subclasses can reuse it.
    """
    handlers: list[Handler] = []
    seen: set[tuple[str, int]] = set()

    # Walk the MRO from base to leaf. At each level, inherit handlers already
    # recorded on an evented base, then claim pending handlers declared on that
    # base. This keeps strict MRO order, so base handlers always run before the
    # handlers of their subclasses, including mixins.
    for base in cls.__mro__:
        for handler in getattr(base, _EVENTED_HANDLERS, ()):
            identity = (handler.event, id(handler.method))
            if identity not in seen:
                seen.add(identity)
                handlers.append(handler)
        for handler in HANDLERS.take(base):
            identity = (handler.event, id(handler.method))
            if identity not in seen:
                seen.add(identity)
                handlers.append(handler)

    setattr(cls, _EVENTED_HANDLERS, handlers)
    return handlers


def evented[Cls: type[Any]](cls: Cls) -> Cls:
    """
    Configure an evented class.

    Evented classes are classes which use an EventEmitter to call instance
    methods during runtime. To achieve this without this helper, you would
    instantiate an `EventEmitter` in the `__init__` method and then call
    `event_emitter.on` for every method on `self`.

    This decorator and the `on` function help make things look a little nicer
    by defining the event handler on the method in the class and then adding
    the `__init__` hook in a wrapper:

    ```py
    from pyee.cls import evented, on

    @evented
    class Evented:
        @on("event")
        def event_handler(self, *args, **kwargs):
            print(self, args, kwargs)

    evented_obj = Evented()

    evented_obj.event_emitter.emit(
        "event", "hello world", numbers=[1, 2, 3]
    )
    ```

    The `__init__` wrapper will create a `self.event_emitter: EventEmitter`
    automatically but you can also define your own event_emitter inside your
    class's unwrapped `__init__` method. For example, to use this
    decorator with a `TwistedEventEmitter`::

    ```py
    @evented
    class Evented:
        def __init__(self):
            self.event_emitter = TwistedEventEmitter()

        @on("event")
        async def event_handler(self, *args, **kwargs):
            await self.some_async_action(*args, **kwargs)
    ```

    Args:
        cls: Class to configure. `__init__` is wrapped so each instance
            registers the methods marked with `on`.

    Returns:
        The same class, after `__init__` is wrapped.
    """
    handlers = _collect_handlers(cls)

    og_init: Callable = cls.__init__

    @wraps(cls.__init__)
    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        og_init(self, *args, **kwargs)
        if not hasattr(self, "event_emitter"):
            self.event_emitter = EventEmitter()

        registered: set[tuple[str, int]]
        existing = getattr(self, _EVENTED_LISTENERS, None)
        if isinstance(existing, set):
            registered = existing
        else:
            registered = set()
            setattr(self, _EVENTED_LISTENERS, registered)

        for h in handlers:
            identity = (h.event, id(h.method))
            if identity in registered:
                # A parent class in the same ``__init__`` chain already
                # registered this handler for this instance.
                continue
            registered.add(identity)
            # The key identifies the handler's declaration and the instance it
            # is bound to, while the value is the closure that actually runs.
            # Keeping them separate lets distinct instances sharing one emitter
            # coexist, while ``remove_listener`` removes by the same key.
            self.event_emitter._add_event_handler(
                h.event,
                cast(Callable, (h.method, self)),
                _bind(self, h.method),
            )

    cls.__init__ = init

    return cls


def remove_listener(instance: Any, event: str, method: Callable) -> Any | None:
    """Remove a handler registered by `evented` from an instance's emitter.

    Args:
        instance: Evented instance whose `event_emitter` holds the listener.
        event: Event the handler was registered for.
        method: The class-level method originally marked with `on`.

    Returns:
        The removed bound listener, or `None` when no matching listener
        exists.
    """
    registered: set[tuple[str, int]] = getattr(instance, _EVENTED_LISTENERS, set())
    identity = (event, id(method))
    if identity in registered:
        registered.discard(identity)
        key = cast(Callable, (method, instance))
        instance.event_emitter.remove_listener(event, key)
        return key
    return None
