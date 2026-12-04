"""Phase P8 in pipekit-cycle: `Cycle` and `Recurrence` end early on a `Stop`.

Gates G8-1, G8-3, G8-4 and G8-6 of ``packages/pipekit-ops/docs/design/roadmap.md``,
and G10-5, a `Deadline` inside a `Cycle`.
"""

from __future__ import annotations

from typing import Any

import pytest
from pipekit_cycle import Cycle, Recurrence
from pipekit_ops import (
    Const,
    Deadline,
    Operator,
    Sequential,
    StatefulOperator,
    Stop,
    opened,
    pipeline_hash,
)


class Count(StatefulOperator):
    """``(x, k) -> (x + 1, k + 1)``; raises at the call that would make step ``at``."""

    # fixed, so the pinned hashes below do not depend on how pytest imports this file
    __module__ = "pipekit_cycle_tests.cycle_stop"

    def __init__(self, at: int = 0, error: str = "stop") -> None:
        self.at = at
        self.error = error

    def _apply(self, x: int, k: int) -> tuple[int, int]:
        if self.at and k + 1 == self.at:
            if self.error == "stop":
                raise Stop("budget spent", f"carrier at step {self.at}")
            raise ValueError("diverged")
        return x + 1, k + 1


class Never(Operator):
    def _apply(self, state: Any) -> bool:
        return False


def test_g8_1_a_stop_at_step_4_returns_its_carrier_and_the_state_after_step_3():
    cycle = Cycle(step_op=Count(at=4), n_steps=10)
    carrier, state = cycle(0, 0)
    assert carrier == "carrier at step 4"
    assert state == 3
    assert cycle.stop is not None
    assert cycle.stop.reason == "budget spent"
    assert cycle.steps_done == 3


def test_g8_3_a_call_that_runs_to_the_end_resets_the_stop():
    step = Count(at=4)
    cycle = Cycle(step_op=step, n_steps=10)
    cycle(0, 0)
    step.at = 0
    assert cycle(0, 0) == (10, 10)
    assert cycle.stop is None
    assert cycle.steps_done == 10


@pytest.mark.parametrize(
    "make",
    [
        lambda: Cycle(step_op=Count(at=4, error="value"), n_steps=10),
        lambda: Recurrence(Count(at=4, error="value"), Never(), max_iters=10),
    ],
)
def test_g8_4_other_exceptions_propagate(make):
    with pytest.raises(ValueError, match="diverged"):
        make()(0, 0)


def test_the_history_keeps_finished_steps_only():
    cycle = Cycle(step_op=Count(at=4), n_steps=10, save_history=True)
    cycle(0, 0)
    assert cycle.history == [(1, 1), (2, 2), (3, 3)]


def test_recurrence_stopped_at_iteration_2():
    loop = Recurrence(Count(at=2), Never(), max_iters=10)
    carrier, state = loop(0, 0)
    assert (carrier, state) == ("carrier at step 2", 1)
    assert loop.iters == 1
    assert loop.converged is False
    assert loop.stop is not None and loop.stop.reason == "budget spent"


def test_recurrence_honours_a_stop_raised_by_its_condition():
    class StopsAt3(Operator):
        def _apply(self, k: int) -> bool:
            if k == 3:
                raise Stop("steady state", "spun up", complete=True)
            return False

    loop = Recurrence(Count(), StopsAt3(), max_iters=10)
    assert loop(0, 0) == ("spun up", 3)
    assert loop.iters == 3
    assert loop.converged is False
    assert loop.stop is not None and loop.stop.complete is True
    loop.condition_op = Never()
    loop(0, 0)
    assert loop.stop is None


# computed with _cycle.py at 79b28a4, before the cycles caught `Stop`
_PINNED = {
    "cycle": "b8903f41643c809b0af7314da05b0c50a8059f875e9b032e4faa72c22698077b",
    "recurrence": "6d1777f0d6ec1123bcce42446ea32a62c2f451bb8d70cae5f7edfbc21acfe187",
}


def test_g8_6_hashes_are_unchanged():
    cycle = Cycle(step_op=Count(at=4), n_steps=10, save_history=True)
    loop = Recurrence(Count(), Const(True), max_iters=5)
    assert pipeline_hash(cycle) == _PINNED["cycle"]
    assert pipeline_hash(loop) == _PINNED["recurrence"]
    cycle(0, 0)  # sets cycle.stop and cycle.steps_done
    assert pipeline_hash(cycle) == _PINNED["cycle"]


class FakeClock:
    """Reads 0 at the first read, then 1, 2, … s at each later read."""

    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_g10_5_a_deadline_inside_a_cycle_stops_it_resumably():
    step = Sequential([Count(), Deadline(2.5, clock=FakeClock())])
    cycle = Cycle(step_op=step, n_steps=10)
    with opened(step):
        carrier, state = cycle(0, 0)
    assert state == 2
    assert carrier == 3  # the guard runs after the step advanced
    assert cycle.stop is not None and cycle.stop.resumable is True
    assert cycle.steps_done == 2
