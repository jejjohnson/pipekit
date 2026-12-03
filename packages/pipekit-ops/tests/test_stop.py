"""Phase P8 (pipekit-ops part): `Stop`, and `Until` honouring it (G8-2, G8-5).

`Stop` subclasses `BaseException`, so it passes through `Try`, `Retry`,
`Timeout` and `Map`, which catch `Exception`, without a change to them.
"""

from __future__ import annotations

import logging
import pickle

import pytest
from pipekit_ops import (
    Const,
    Identity,
    Lambda,
    Map,
    Operator,
    Retry,
    Stop,
    Timeout,
    Try,
    Until,
    pipeline_hash,
)
from pipekit_ops.core import Stop as CoreStop


class StopAt(Operator):
    """Doubles its input, and raises `Stop` at its ``at``-th call (1-based)."""

    def __init__(self, at: int, **flags: bool) -> None:
        self.at = at
        self.flags = flags
        self.calls = 0

    def _apply(self, x: float) -> float:
        self.calls += 1
        if self.calls == self.at:
            raise Stop(f"call {self.calls}", x, **self.flags)
        return 2 * x


class StopOnItem(Operator):
    """Raises `Stop` on the item ``item``; passes every other item through."""

    def __init__(self, item: int) -> None:
        self.item = item

    def _apply(self, x: int) -> int:
        if x == self.item:
            raise Stop("item", x, resumable=True)
        return x


# --- the exception ---------------------------------------------------------


def test_stop_is_a_base_exception_not_an_exception():
    assert issubclass(Stop, BaseException)
    assert not issubclass(Stop, Exception)
    assert CoreStop is Stop
    assert Stop.__module__ == "pipekit_ops"


def test_g8_2_flags_default_to_false():
    with pytest.raises(Stop) as caught:
        raise Stop("budget")
    stop = caught.value
    assert (stop.reason, stop.carrier) == ("budget", None)
    assert stop.resumable is False
    assert stop.complete is False
    assert str(stop) == "budget"


@pytest.mark.parametrize(
    ("resumable", "complete"), [(True, False), (False, True), (True, True)]
)
def test_g8_2_flags_reach_the_caught_exception(resumable, complete):
    with pytest.raises(Stop) as caught:
        StopAt(1, resumable=resumable, complete=complete)(3.0)
    assert caught.value.resumable is resumable
    assert caught.value.complete is complete
    assert caught.value.carrier == 3.0


def test_g8_5_pickle_keeps_reason_carrier_and_flags():
    back = pickle.loads(pickle.dumps(Stop("r", 1.0, resumable=True)))
    assert type(back) is Stop
    assert (back.reason, back.carrier, back.resumable, back.complete) == (
        "r",
        1.0,
        True,
        False,
    )
    back = pickle.loads(pickle.dumps(Stop("s", [1, 2], complete=True)))
    assert (back.reason, back.carrier, back.resumable, back.complete) == (
        "s",
        [1, 2],
        False,
        True,
    )


# --- Until -----------------------------------------------------------------


def test_until_returns_the_carrier_of_a_stop_at_the_third_call():
    op = StopAt(3, resumable=True)
    until = Until(op, Const(False), max_iter=10)
    # x₀ = 1, x₁ = 2, x₂ = 4; the third call raises with x₂
    assert until(1.0) == 4.0
    assert op.calls == 3
    assert until.stop is not None
    assert until.stop.reason == "call 3"
    assert until.stop.carrier == 4.0
    assert until.stop.resumable is True


def test_until_resets_stop_on_a_call_that_ends_normally():
    op = StopAt(3)
    until = Until(op, Lambda(lambda x: x > 100), max_iter=20)
    until(1.0)
    assert until.stop is not None and until.stop.reason == "call 3"
    # op.calls is now past 3, so the next run ends on pred
    assert until(1.0) == 128.0
    assert until.stop is None


def test_until_honours_a_stop_raised_by_pred():
    def pred(x):
        if x >= 4:
            raise Stop("pred", x, complete=True)
        return False

    until = Until(Lambda(lambda x: 2 * x), Lambda(pred), max_iter=10)
    assert until(1) == 4
    assert until.stop is not None and until.stop.complete is True


def test_until_lets_other_exceptions_through():
    until = Until(Lambda(lambda x: 1 / 0), Const(False), max_iter=3)
    with pytest.raises(ZeroDivisionError):
        until(1)
    assert until.stop is None


def test_until_starts_with_no_stop():
    assert Until(Identity(), Const(True), max_iter=1).stop is None


def test_until_hash_unchanged():
    # pinned at be1b64a, before P8
    until = Until(Identity(), Const(True), max_iter=3)
    assert (
        pipeline_hash(until)
        == "6f95c3ac554315cd7cfd6a6cfe745ce65d7ff1e05a351c6dd3da8473457e7fa2"
    )
    until(1)
    assert pipeline_hash(until) == pipeline_hash(
        Until(Identity(), Const(True), max_iter=3)
    )


# --- pass-through ----------------------------------------------------------


def test_stop_passes_through_try():
    with pytest.raises(Stop, match="call 1"):
        Try(StopAt(1), Const(0), on=(Exception,))(1.0)


def test_stop_passes_through_retry_after_one_call():
    op = StopAt(1)
    with pytest.raises(Stop, match="call 1"):
        Retry(op, attempts=3, base_delay=0, on=(Exception,))(1.0)
    assert op.calls == 1


def test_stop_passes_through_timeout():
    with pytest.raises(Stop) as caught:
        Timeout(StopAt(1, resumable=True), 1.0)(5.0)
    assert caught.value.carrier == 5.0
    assert caught.value.resumable is True


def test_try_catches_stop_only_when_asked():
    assert Try(StopAt(1), Const(0), on=(Stop,))(1.0) == 0


@pytest.mark.parametrize("executor", ["serial", "thread"])
@pytest.mark.parametrize("on_error", ["raise", "collect", "log_and_continue"])
def test_stop_passes_through_map(executor, on_error, caplog):
    stage = Map(StopOnItem(3), executor=executor, on_error=on_error)
    with caplog.at_level(logging.DEBUG), pytest.raises(Stop) as caught:
        stage(range(10))
    # a Stop, not a MapError, and nothing logged as a failed item
    assert type(caught.value) is Stop
    assert caught.value.carrier == 3
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
