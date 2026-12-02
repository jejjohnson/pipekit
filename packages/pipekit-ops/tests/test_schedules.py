"""Phase P7: the schedules (`EveryN`, `EveryWallSeconds`, `EveryInterval`), the
combinators `AnyOf` and `AllOf`, and `When` (gates G7-1 to G7-7)."""

from __future__ import annotations

import pickle

import pytest
from pipekit_ops import (
    AllOf,
    AnyOf,
    Branch,
    Const,
    EveryInterval,
    EveryN,
    EveryWallSeconds,
    Get,
    GetIn,
    Identity,
    Lambda,
    Operator,
    Switch,
    When,
    dumps,
    loads,
    pipeline_hash,
)
from pipekit_ops.testing import assert_round_trip


def due_calls(pred, inputs) -> list[int]:
    """The 1-based calls at which ``pred`` was due."""
    return [k for k, x in enumerate(inputs, start=1) if pred(x)]


class FakeClock:
    """Reads ``step · k`` at its k-th reading after the first (which reads 0)."""

    def __init__(self, step: float) -> None:
        self.step = step
        self.k = -1

    def __call__(self) -> float:
        self.k += 1
        return self.step * self.k


# --- G7-1 to G7-4: when each schedule is due -------------------------------


def test_g7_1_every_n_counts_calls():
    assert due_calls(EveryN(3), range(10)) == [3, 6, 9]


def test_g7_2_every_wall_seconds_on_a_fake_clock():
    # read once (0) when made, then 0.4·k s at call k
    clock = FakeClock(0.4)
    due = EveryWallSeconds(1.0, clock=clock)
    assert clock.k == 0
    assert due_calls(due, range(10)) == [3, 6, 9]


def test_g7_3_every_interval_on_uneven_steps():
    times = [0.3, 0.6, 0.9, 1.2, 1.5, 2.1, 2.2]
    due = EveryInterval(1.0, key=Get("t"))
    assert [t for t in times if due({"t": t})] == [1.2, 2.1]


def test_g7_3_one_rounding_error_short_reaches_the_multiple():
    t = 0.0
    for _ in range(10):  # not sum(), which compensates the rounding since 3.12
        t += 0.1
    assert t == 0.9999999999999999
    due = EveryInterval(1.0, key=Get("t"))
    assert due({"t": 0.5}) is False
    assert due({"t": t}) is True
    # and it is not due again on reaching 1.0 exactly
    assert due({"t": 1.0}) is False


def test_every_interval_jumping_several_multiples_is_due_once():
    due = EveryInterval(1.0, key=Get("t"))
    assert due_calls(due, [{"t": 0.5}, {"t": 3.5}, {"t": 3.9}]) == [2]


def test_every_interval_counts_from_the_origin():
    due = EveryInterval(86_400.0, key=GetIn(["info", "t1"]), origin=43_200.0)
    times = [50_000.0, 100_000.0, 129_600.0, 200_000.0]
    assert due_calls(due, [{"info": {"t1": t}} for t in times]) == [3]


def test_g7_4_any_of_asks_every_child():
    assert due_calls(AnyOf(EveryN(2), EveryN(3)), range(6)) == [2, 3, 4, 6]


def test_all_of_asks_every_child():
    # a short-circuit would stop EveryN(3) counting on odd calls
    assert due_calls(AllOf(EveryN(2), EveryN(3)), range(12)) == [6, 12]


def test_schedules_return_bools():
    assert AnyOf(Const(1))(None) is True
    assert AllOf(Const(1), Const(0))(None) is False


# --- When ------------------------------------------------------------------


def test_when_runs_a_branch_on_the_schedule():
    stage = When(EveryN(2), Const("ckpt"))
    assert [stage(i) for i in range(4)] == [0, "ckpt", 2, "ckpt"]


def test_when_takes_if_false():
    stage = When(Get("ok"), Const("yes"), Const("no"))
    assert stage({"ok": False}) == "no"
    assert stage({"ok": True}) == "yes"


def test_when_is_not_flagged():
    assert When.forbid_in_yaml is False
    assert Branch.forbid_in_yaml is True


# --- G7-5: round trip ------------------------------------------------------

ROUND_TRIPS = {
    "EveryN": (lambda: EveryN(2), None),
    "EveryWallSeconds": (lambda: EveryWallSeconds(1800.0), None),
    "EveryInterval": (lambda: EveryInterval(1.0, key=Get("t"), origin=0.5), {"t": 2}),
    "AnyOf": (lambda: AnyOf(EveryN(20), EveryWallSeconds(1800.0)), None),
    "AllOf": (lambda: AllOf(EveryN(2), Const(True)), None),
    "When": (lambda: When(EveryN(2), Identity()), 3.0),
}


@pytest.mark.parametrize("name", ROUND_TRIPS)
def test_g7_5_round_trips(name):
    make, x = ROUND_TRIPS[name]
    assert_round_trip(make(), x)


def test_g7_5_a_loaded_schedule_starts_from_zero():
    due = EveryN(2)
    assert due(None) is False
    back = loads(dumps(due))
    # the original is due now; the loaded copy has counted nothing
    assert due(None) is True
    assert back(None) is False


def test_g7_5_configs():
    assert EveryN(3).get_config() == {"n": 3}
    assert EveryWallSeconds(2.0).get_config() == {"seconds": 2.0}
    pipeline = When(AnyOf(EveryN(20), EveryWallSeconds(1800.0)), Identity())
    assert loads(dumps(pipeline)).pred.preds[1].seconds == 1800.0


def test_schedules_pickle():
    due = pickle.loads(pickle.dumps(AnyOf(EveryN(2), EveryWallSeconds(1.0))))
    assert isinstance(due, AnyOf)


# --- G7-6: Branch and Switch keep their hashes ------------------------------


def is_big(x):
    return x > 1


def kind(x):
    return "a"


def test_g7_6_branch_and_switch_hashes_unchanged():
    # pinned at be1b64a, before P7
    assert (
        pipeline_hash(Branch(is_big, Const(1)))
        == "810d0a848a71fec4e5fdfa17dee898675d0f256d3ddba6af103b9a8b010bfb2b"
    )
    assert (
        pipeline_hash(Switch(kind, {"a": Const(1)}))
        == "466348c5b9ec31a85c3719f26f07699b7e400b9f7fa2890fcf97c0c8a32ab2af"
    )


# --- G7-7: bare callables refused ------------------------------------------


@pytest.mark.parametrize(
    "build",
    [
        lambda: EveryInterval(1.0, key=lambda x: x["t"]),
        lambda: AnyOf(EveryN(2), lambda x: True),
        lambda: AllOf(lambda x: True),
        lambda: When(lambda x: True, Identity()),
    ],
    ids=["EveryInterval.key", "AnyOf child", "AllOf child", "When.pred"],
)
def test_g7_7_bare_callables_refused(build):
    with pytest.raises(TypeError, match="Lambda"):
        build()


class AsyncFalse(Operator):
    """A predicate with an ``async def _apply`` that would answer False."""

    async def _apply(self, x):
        return False


@pytest.mark.parametrize(
    "build",
    [
        lambda: When(AsyncFalse(), Identity()),
        lambda: When(EveryN(1), AsyncFalse()),
        lambda: When(EveryN(1), Identity(), AsyncFalse()),
        lambda: EveryInterval(1.0, key=AsyncFalse()),
        lambda: AnyOf(EveryN(2), AsyncFalse()),
        lambda: AllOf(AsyncFalse()),
    ],
    ids=[
        "When.pred",
        "When.if_true",
        "When.if_false",
        "EveryInterval.key",
        "AnyOf",
        "AllOf",
    ],
)
def test_async_children_are_refused(build):
    # a coroutine is truthy, so an async predicate would always pick if_true
    with pytest.raises(TypeError, match="AsyncFalse, whose _apply is async"):
        build()


def test_lambda_wrapped_is_accepted():
    assert When(Lambda(lambda x: x > 1), Const("big"))(2) == "big"


# --- argument checks -------------------------------------------------------


@pytest.mark.parametrize("n", [0, -1, 2.0, True])
def test_every_n_refuses_a_bad_period(n):
    with pytest.raises(ValueError, match=r"EveryN\.n"):
        EveryN(n)


def test_every_wall_seconds_refuses_a_bad_interval():
    with pytest.raises(ValueError, match="seconds"):
        EveryWallSeconds(0.0)


def test_every_interval_refuses_a_bad_interval():
    with pytest.raises(ValueError, match="interval"):
        EveryInterval(-1.0, key=Get("t"))


@pytest.mark.parametrize("cls", [AnyOf, AllOf])
def test_combinators_need_a_child(cls):
    with pytest.raises(ValueError, match="at least one"):
        cls()


def test_when_refuses_a_non_operator_branch():
    with pytest.raises(TypeError, match="if_true"):
        When(EveryN(2), "not an operator")
