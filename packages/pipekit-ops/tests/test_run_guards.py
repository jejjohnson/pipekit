"""Phase P10: `Deadline` and `StopOnSignal` (gates G10-1 to G10-4 and G10-6).

G10-5, a guard inside a ``pipekit_cycle.Cycle``, is in pipekit-cycle's tests.
"""

from __future__ import annotations

import math
import os
import signal
import threading

import pytest
from pipekit_ops import (
    Deadline,
    Identity,
    Sequential,
    Stop,
    StopOnSignal,
    dumps,
    loads,
    opened,
)
from pipekit_ops.testing import assert_round_trip


class FakeClock:
    """Reads 0 at the first read, then 1, 2, … s at each later read."""

    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_g10_1_deadline_passes_through_then_stops_resumably():
    guard = Deadline(2.5, clock=FakeClock())
    x1, x2, x3 = object(), object(), object()
    with pytest.raises(Stop) as info, opened(guard):
        assert guard(x1) is x1
        assert guard(x2) is x2
        guard(x3)
    stop = info.value
    assert stop.resumable is True
    assert stop.complete is False
    assert stop.carrier is x3
    assert stop.reason == "deadline of 2.5 s passed after 3 s"


def test_deadline_never_opened_starts_at_its_first_call():
    guard = Deadline(2.5, clock=FakeClock())
    assert [guard(i) for i in range(3)] == [0, 1, 2]  # elapsed 0, 1, 2 s
    with pytest.raises(Stop, match="after 3 s"):
        guard(3)


def test_deadline_restarts_its_clock_each_run():
    guard = Deadline(1.5, clock=FakeClock())
    for _ in range(2):
        with opened(guard):
            assert guard(1) == 1  # one second after open


@pytest.mark.parametrize("seconds", [0.0, -1.0, math.inf, math.nan])
def test_deadline_refuses_a_budget_that_is_not_finite_and_positive(seconds):
    with pytest.raises(ValueError, match="finite and > 0"):
        Deadline(seconds)


def test_g10_2_stop_on_signal_stops_at_the_next_call():
    guard = StopOnSignal()
    with pytest.raises(Stop) as info, opened(guard):
        assert guard(1) == 1
        os.kill(os.getpid(), signal.SIGTERM)
        guard(2)
    assert "SIGTERM" in info.value.reason
    assert info.value.resumable is True
    assert info.value.carrier == 2


@pytest.mark.parametrize("raises", [False, True])
def test_g10_3_handlers_are_restored(raises):
    def mine(signum, frame):
        return None

    before_int = signal.getsignal(signal.SIGINT)
    previous = signal.signal(signal.SIGTERM, mine)
    try:
        guard = StopOnSignal()
        with pytest.raises(ValueError) if raises else _nothing(), opened(guard):
            assert signal.getsignal(signal.SIGTERM) is not mine
            if raises:
                raise ValueError("boom")
        assert signal.getsignal(signal.SIGTERM) is mine
        assert signal.getsignal(signal.SIGINT) is before_int
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_g10_4_open_outside_the_main_thread_raises():
    errors: list[BaseException] = []

    def run() -> None:
        try:
            StopOnSignal().open()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert len(errors) == 1
    assert isinstance(errors[0], ValueError)
    assert "main thread" in str(errors[0])


def test_a_call_from_another_thread_than_the_opener_raises():
    guard = StopOnSignal()
    errors: list[BaseException] = []

    def run() -> None:
        try:
            guard(1)
        except BaseException as exc:
            errors.append(exc)

    with opened(guard):
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    assert len(errors) == 1
    assert "outer loop" in str(errors[0])


def test_a_signal_named_twice_still_restores_the_original_handler():
    def mine(signum, frame):
        return None

    previous = signal.signal(signal.SIGTERM, mine)
    try:
        guard = StopOnSignal(["SIGTERM", "SIGTERM", signal.SIGTERM])
        assert guard.signals == (signal.SIGTERM,)
        with opened(guard):
            pass
        assert signal.getsignal(signal.SIGTERM) is mine
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_a_failed_open_puts_back_the_handlers_it_installed(monkeypatch):
    def mine(signum, frame):
        return None

    previous = signal.signal(signal.SIGTERM, mine)
    real = signal.signal

    def refuse_sigint(signum, handler):
        if signum == signal.SIGINT and handler is not signal.default_int_handler:
            raise OSError("refused")
        return real(signum, handler)

    try:
        guard = StopOnSignal(["SIGTERM", "SIGINT"])
        monkeypatch.setattr(signal, "signal", refuse_sigint)
        with pytest.raises(OSError, match="refused"), opened(guard):
            pytest.fail("the block must not run")
        assert signal.getsignal(signal.SIGTERM) is mine
        assert guard(1) == 1  # not open: passes through
    finally:
        monkeypatch.undo()
        signal.signal(signal.SIGTERM, previous)


def test_stop_on_signal_never_opened_passes_through():
    assert StopOnSignal()(5) == 5


def test_stop_on_signal_takes_names_numbers_and_members():
    guard = StopOnSignal(["SIGTERM", int(signal.SIGINT)])
    assert guard.signals == (signal.SIGTERM, signal.SIGINT)
    assert guard.get_config() == {"signals": ["SIGTERM", "SIGINT"]}


@pytest.mark.parametrize(
    "signals", [[], ["SIGNOPE"], [10_000], ["SIGKILL"], ["SIGSTOP"]]
)
def test_stop_on_signal_refuses_bad_signals(signals):
    with pytest.raises(ValueError):
        StopOnSignal(signals)


@pytest.mark.parametrize(
    "make", [lambda: Deadline(3600.0), lambda: StopOnSignal(["SIGTERM"])]
)
def test_g10_6_round_trip(make):
    assert_round_trip(make(), 3.0)


def test_a_loaded_deadline_reads_its_own_clock():
    loaded = loads(dumps(Sequential([Identity(), Deadline(60.0, clock=FakeClock())])))
    assert loaded.operators[1].get_config() == {"seconds": 60.0}
    assert loaded(4) == 4


class _nothing:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
