import threading
from collections.abc import Callable
from pickle import dumps, loads
from unittest.mock import Mock

from pytest import raises

from pyee import EventEmitter
from pyee.base import Handler


class PyeeTestException(Exception):
    pass


def _registered(ee: EventEmitter, event: str) -> list[tuple[Callable, Callable]]:
    return [(key, handler.f) for key, handler in ee._events[event].items()]


def test_emit_sync():
    """Basic synchronous emission works"""

    call_me = Mock()
    ee = EventEmitter()

    @ee.on("event")
    def event_handler(data, **kwargs):
        call_me()
        assert data == "emitter is emitted!"

    assert ee.event_names() == {"event"}

    # Making sure data is passed propers
    ee.emit("event", "emitter is emitted!", error=False)

    call_me.assert_called_once()


def test_emit_error():
    """Errors raise with no event handler, otherwise emit on handler"""

    call_me = Mock()
    ee = EventEmitter()

    test_exception = PyeeTestException("lololol")

    with raises(PyeeTestException):
        ee.emit("error", test_exception)

    @ee.on("error")
    def on_error(exc):
        call_me()

    assert ee.event_names() == {"error"}

    # No longer raises and error instead return True indicating handled
    assert ee.emit("error", test_exception) is True
    call_me.assert_called_once()


def test_emit_return():
    """Emit returns True when handlers are registered on an event, and false
    otherwise.
    """

    call_me = Mock()
    ee = EventEmitter()

    assert ee.event_names() == set()

    # make sure emitting without a callback returns False
    assert not ee.emit("data")

    # add a callback
    ee.on("data")(call_me)

    # should return True now
    assert ee.emit("data")


def test_new_listener_event():
    """The 'new_listener' event fires whenever a new listener is added."""

    call_me = Mock()
    ee = EventEmitter()

    ee.on("new_listener", call_me)

    # Should fire new_listener event
    @ee.on("event")
    def event_handler(data):
        pass

    assert ee.event_names() == {"new_listener", "event"}

    call_me.assert_called_once_with("event", event_handler)


def test_listener_removal():
    """Removing listeners removes the correct listener from an event."""

    ee = EventEmitter()

    # Some functions to pass to the EE
    def first():
        return 1

    ee.on("event", first)

    @ee.on("event")
    def second():
        return 2

    @ee.on("event")
    def third():
        return 3

    def fourth():
        return 4

    ee.on("event", fourth)

    assert ee.event_names() == {"event"}

    assert _registered(ee, "event") == [
        (first, first),
        (second, second),
        (third, third),
        (fourth, fourth),
    ]

    ee.remove_listener("event", second)

    assert _registered(ee, "event") == [
        (first, first),
        (third, third),
        (fourth, fourth),
    ]

    ee.remove_listener("event", first)
    assert _registered(ee, "event") == [(third, third), (fourth, fourth)]

    ee.remove_all_listeners("event")
    assert "event" not in ee._events
    assert ee.event_names() == set()


def test_remove_all_listeners_clears_every_event():
    """`remove_all_listeners()` with no argument removes every event."""

    ee = EventEmitter()

    @ee.on("a")
    def a_handler():
        pass

    @ee.on("b")
    def b_handler():
        pass

    assert ee.event_names() == {"a", "b"}

    ee.remove_all_listeners()

    assert ee._events == {}
    assert ee.event_names() == set()
    assert ee.emit("a") is False
    assert ee.emit("b") is False


def test_listener_removal_on_emit():
    """Test that a listener removed during an emit is called inside the current
    emit cycle.
    """

    call_me = Mock()
    ee = EventEmitter()

    def should_remove():
        ee.remove_listener("remove", call_me)

    ee.on("remove", should_remove)
    ee.on("remove", call_me)

    assert ee.event_names() == {"remove"}

    ee.emit("remove")

    call_me.assert_called_once()

    call_me.reset_mock()

    # Also test with the listeners added in the opposite order
    ee = EventEmitter()
    ee.on("remove", call_me)
    ee.on("remove", should_remove)

    assert ee.event_names() == {"remove"}

    ee.emit("remove")

    call_me.assert_called_once()


def test_listener_removal_on_repeated_emit():
    """A cleanup handler can remove the same listener on subsequent emits."""

    ee = EventEmitter()
    call_me = Mock()

    def cleanup():
        ee.remove_listener("event", call_me)

    ee.on("event", cleanup)
    ee.on("event", call_me)

    assert ee.emit("event") is True
    assert ee.emit("event") is True

    call_me.assert_called_once()
    assert ee.listeners("event") == [cleanup]
    assert ee.event_names() == {"event"}


def test_removing_unknown_listener_preserves_other_listeners():
    """Removing an unregistered handler does not affect registered handlers."""

    ee = EventEmitter()
    listener = Mock()
    unknown_listener = Mock()
    ee.on("event", listener)

    ee.remove_listener("event", unknown_listener)

    assert ee.listeners("event") == [listener]
    assert ee.emit("event") is True
    listener.assert_called_once()
    unknown_listener.assert_not_called()


def test_once():
    """Test that `once()` method works propers."""

    # very similar to "test_emit" but also makes sure that the event
    # gets removed afterwards

    call_me = Mock()
    ee = EventEmitter()

    def once_handler(data):
        assert data == "emitter is emitted!"
        call_me()

    # Tests to make sure that after event is emitted that it's gone.
    ee.once("event", once_handler)

    assert ee.event_names() == {"event"}

    ee.emit("event", "emitter is emitted!")

    call_me.assert_called_once()

    assert ee.event_names() == set()

    assert "event" not in ee._events


def test_once_removal():
    """Removal of once functions works"""

    ee = EventEmitter()

    def once_handler(data):
        pass

    handle = ee.once("event", once_handler)

    assert handle == once_handler
    assert ee.event_names() == {"event"}

    ee.remove_listener("event", handle)

    assert "event" not in ee._events
    assert ee.event_names() == set()


def test_once_is_removed_before_reentrant_emit():
    """A once handler must not run again during its own nested emission."""
    ee = EventEmitter()
    calls = []

    @ee.once("event")
    def once_handler(value):
        calls.append(("once", value))
        if value == 1:
            assert ee.emit("event", 2) is True

    @ee.on("event")
    def persistent_handler(value):
        calls.append(("persistent", value))

    assert ee.emit("event", 1) is True
    assert calls == [("once", 1), ("persistent", 2), ("persistent", 1)]
    assert ee.listeners("event") == [persistent_handler]

    assert ee.emit("event", 3) is True
    assert calls[-1] == ("persistent", 3)
    assert len(calls) == 4


def test_listeners():
    """`listeners()` returns a copied list of listeners."""

    call_me = Mock()
    ee = EventEmitter()

    @ee.on("event")
    def event_handler():
        pass

    @ee.once("event")
    def once_handler():
        pass

    listeners = ee.listeners("event")

    assert listeners[0] == event_handler
    assert listeners[1] == once_handler

    # listeners is a copy, you can't mutate the innards this way
    listeners[0] = call_me

    ee.emit("event")

    call_me.assert_not_called()


def test_listeners_does_work_with_unknown_listeners():
    """`listeners()` should not throw."""
    ee = EventEmitter()
    listeners = ee.listeners("event")
    assert listeners == []


def test_properties_preserved():
    """Test that the properties of decorated functions are preserved."""

    call_me = Mock()
    call_me_also = Mock()
    ee = EventEmitter()

    @ee.on("always")
    def always_event_handler():
        """An event handler."""
        call_me()

    @ee.once("once")
    def once_event_handler():
        """Another event handler."""
        call_me_also()

    assert always_event_handler.__doc__ == "An event handler."
    assert once_event_handler.__doc__ == "Another event handler."

    always_event_handler()
    call_me.assert_called_once()

    once_event_handler()
    call_me_also.assert_called_once()

    call_me_also.reset_mock()

    # Calling the event handler directly doesn't clear the handler
    ee.emit("once")
    call_me_also.assert_called_once()


def test_if_serializable():
    """`pickle`ing should not throw."""
    ee = EventEmitter()
    ee_copy = loads(dumps(ee))
    assert ee._lock
    assert ee_copy._lock


def test_once_runs_exactly_once_under_concurrent_emit():
    """Two concurrent emits must run a `once` handler exactly once."""
    ee = EventEmitter()
    calls = []

    @ee.once("first_login")
    def audit_hook():
        calls.append(1)

    barrier = threading.Barrier(2)
    results = []

    def emit() -> None:
        barrier.wait()
        results.append(ee.emit("first_login"))

    threads = [threading.Thread(target=emit) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == [1]
    assert ee.event_names() == set()
    # At least one emission observed the subscriber; neither ran the hook twice.
    assert any(results)


def test_once_failure_is_not_silently_lost_or_duplicated():
    """A raising `once` handler runs once, is removed, and still raises."""
    ee = EventEmitter()
    runs = []

    @ee.once("event")
    def flaky():
        runs.append(1)
        raise PyeeTestException("boom")

    with raises(PyeeTestException):
        ee.emit("event")

    assert runs == [1]
    assert ee.event_names() == set()


def test_a_raising_handler_does_not_block_later_handlers():
    """One failure must not prevent later handlers from running."""
    ee = EventEmitter()
    after = Mock()

    @ee.on("event")
    def boom():
        raise PyeeTestException("first")

    ee.on("event", after)

    with raises(PyeeTestException):
        ee.emit("event")

    after.assert_called_once()


def test_emit_result_distinguishes_subscribed_from_completed():
    """`EmitResult` separates "no listeners" from "did not finish"."""
    from pyee.base import EmitResult

    ee = EventEmitter()

    result = ee._call_handlers("nope", (), {})
    assert bool(result) is False
    assert result.subscribed is False
    assert result.completed is True

    ee.on("data", lambda: None)
    result = ee._call_handlers("data", (), {})
    assert bool(result) is True
    assert result.subscribed is True
    assert result.completed is True

    claimed_result = EmitResult(subscribed=True, completed=False)
    assert bool(claimed_result) is True
    assert claimed_result.completed is False


def test_handler_state_machine_claims_atomically():
    """Only the first `PENDING -> RUNNING` transition wins the claim."""
    from pyee.base import HandlerState

    handler = Handler(lambda: None, once=True)

    assert handler.state is HandlerState.PENDING
    assert handler.claim() is True
    assert handler.state is HandlerState.RUNNING
    assert handler.claim() is False

    handler.complete()
    assert handler.state is HandlerState.DONE
    assert handler.claim() is False
