"""Schedules — predicate operators that say whether a step is due on this call.

- `EveryN(n)`: due on calls n, 2n, 3n, … (1-based).
- `EveryWallSeconds(seconds, clock)`: due at least ``seconds`` after it was
  made or last due.
- `EveryInterval(interval, key, origin)`: due when ``key(x)`` passes a
  multiple of ``interval``.
- `AnyOf(*preds)`: due when any child is.
- `AllOf(*preds)`: due when every child is.

Each returns a `bool`. A schedule holds state (a count, a last time, a last
key value) that is not in its config, so a loaded or rebuilt copy starts from
zero. `AnyOf` and `AllOf` call every child on every call, without
short-circuiting, so a counting child advances whatever its siblings say.
``|`` is the pipe on `Operator`, so "or" and "and" are `AnyOf` and `AllOf`.
A bare Python callable given as a key or a child is refused with a
`TypeError` that points to `Lambda`. Put a schedule in a pipeline with `When`.

See the pipekit-ops design, ``roadmap.md`` phase P7.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, ClassVar, Self

from pipekit_ops.core._operator import Operator, nested_config
from pipekit_ops.operators._dicts import _ContainerOperator, require_child
from pipekit_ops.operators._flow import require_sync


__all__ = ["AllOf", "AnyOf", "EveryInterval", "EveryN", "EveryWallSeconds"]

#: Relative tolerance of `EveryInterval`: a value one rounding error short of a
#: multiple counts as reaching it (the factor sesmax-experiment uses).
_REL_TOL = 1e-9


class EveryN(_ContainerOperator):
    """Due on every ``n``-th call.

    due_k = (k mod n = 0), where k = 1, 2, … counts the calls.

    Args:
        n: The period in calls, n ≥ 1.

    Raises:
        ValueError: ``n`` is not an int ≥ 1.

    Examples:
        >>> from pipekit_ops import EveryN
        >>> every_third = EveryN(3)
        >>> [every_third(None) for _ in range(7)]
        [False, False, True, False, False, True, False]
    """

    traceable: ClassVar[bool] = False

    def __init__(self, n: int) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"EveryN.n must be an int >= 1, got {n!r}.")
        self.n = n
        self._count = 0

    def _apply(self, x: Any) -> bool:
        self._count += 1
        return self._count % self.n == 0


class EveryWallSeconds(_ContainerOperator):
    """Due on the first call at least ``seconds`` after it was made or was last due.

    due_k = (τ_k - τ_last ≥ s), with τ_last the clock when the operator was
    made or last due, and s the interval ``seconds``.

    The clock starts when the operator is made, so a loaded copy starts its
    own. ``clock`` is not part of the config: a loaded copy reads
    `time.monotonic`. Pass a fake clock to test a schedule without waiting.

    Args:
        seconds: The interval s > 0, in seconds.
        clock: A callable returning the time in seconds.

    Raises:
        ValueError: ``seconds`` ≤ 0.

    Examples:
        >>> from pipekit_ops import EveryWallSeconds
        >>> ticks = iter([0.0, 0.6, 1.2, 1.5, 2.3])
        >>> due = EveryWallSeconds(1.0, clock=lambda: next(ticks))
        >>> [due(None) for _ in range(4)]
        [False, True, False, True]
    """

    traceable: ClassVar[bool] = False
    __config_exclude__ = ("clock",)

    def __init__(
        self, seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if not seconds > 0:
            raise ValueError(f"EveryWallSeconds.seconds must be > 0, got {seconds!r}.")
        self.seconds = seconds
        self.clock = clock
        self._last = clock()

    def _apply(self, x: Any) -> bool:
        now = self.clock()
        if now - self._last >= self.seconds:
            self._last = now
            return True
        return False


class EveryInterval(_ContainerOperator):
    """Due on the call in which ``key(x)`` passes a multiple of ``interval``.

    c(t) = ⌊(t - t₀) / Δ · (1 + 10⁻⁹)⌋;  due_k = c(t_k) > c(t_{k-1}),

    where t_k is ``key(x)`` at call k, t₀ the ``origin`` (and t_0 before the
    first call), and Δ the ``interval``. The factor 1 + 10⁻⁹ counts a value
    one rounding error short of a multiple as reaching it, and a call that
    jumps over several multiples is due once.

    Args:
        interval: The spacing Δ > 0 of the multiples, in the units of the key.
        key: The `Operator` that reads the number, for example
            ``GetIn(["info", "t1"])``.
        origin: The value t₀ the multiples are counted from.

    Raises:
        TypeError: ``key`` is not an `Operator` (a bare callable is pointed
            to `Lambda`).
        ValueError: ``interval`` ≤ 0.

    Examples:
        >>> from pipekit_ops import EveryInterval, Get
        >>> daily = EveryInterval(1.0, key=Get("t"))
        >>> [daily({"t": t}) for t in (0.4, 0.8, 1.2, 1.9, 3.5)]
        [False, False, True, False, True]
    """

    traceable: ClassVar[bool] = False

    def __init__(self, interval: float, key: Operator, origin: float = 0.0) -> None:
        require_child(key, "EveryInterval", "key")
        require_sync(key, "EveryInterval", "key")
        if not interval > 0:
            raise ValueError(f"EveryInterval.interval must be > 0, got {interval!r}.")
        self.interval = interval
        self.key = key
        self.origin = origin
        self._prev = origin

    def _count(self, t: float) -> int:
        """c(t), the number of multiples of Δ passed since t₀."""
        return math.floor((t - self.origin) / self.interval * (1.0 + _REL_TOL))

    def _apply(self, x: Any) -> bool:
        t = self.key(x)
        due = self._count(t) > self._count(self._prev)
        self._prev = t
        return due


class _AnyAll(_ContainerOperator):
    """Shared plumbing for `AnyOf` and `AllOf`: the children and the config."""

    def __init__(self, *preds: Operator) -> None:
        name = type(self).__name__
        if not preds:
            raise ValueError(f"{name} needs at least one predicate.")
        for i, pred in enumerate(preds):
            require_child(pred, name, f"preds[{i}]")
            require_sync(pred, name, f"preds[{i}]")
        self.preds = tuple(preds)

    def _answers(self, x: Any) -> list[bool]:
        """Every child's answer, each child called once, none skipped."""
        return [bool(pred(x)) for pred in self.preds]

    def get_config(self) -> dict[str, Any]:
        return {"preds": [nested_config(pred) for pred in self.preds]}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        return cls(*config["preds"])

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(map(repr, self.preds))})"


class AnyOf(_AnyAll):
    """True if any child is; every child is called on every call.

    y = p₁(x) or … or pₘ(x), with no short-circuit.

    Args:
        *preds: The predicate `Operator`\\ s, at least one.

    Raises:
        TypeError: a child is not an `Operator` (a bare callable is pointed
            to `Lambda`).
        ValueError: no child is given.

    Examples:
        Every 2nd or every 3rd call; each count advances on every call:

        >>> from pipekit_ops import AnyOf, EveryN
        >>> due = AnyOf(EveryN(2), EveryN(3))
        >>> [due(None) for _ in range(6)]
        [False, True, True, True, False, True]
    """

    def _apply(self, x: Any) -> bool:
        return any(self._answers(x))


class AllOf(_AnyAll):
    """True if every child is; every child is called on every call.

    y = p₁(x) and … and pₘ(x), with no short-circuit.

    Args:
        *preds: The predicate `Operator`\\ s, at least one.

    Raises:
        TypeError: a child is not an `Operator` (a bare callable is pointed
            to `Lambda`).
        ValueError: no child is given.

    Examples:
        >>> from pipekit_ops import AllOf, EveryN
        >>> due = AllOf(EveryN(2), EveryN(3))
        >>> [due(None) for _ in range(6)]
        [False, False, False, False, False, True]
    """

    def _apply(self, x: Any) -> bool:
        return all(self._answers(x))
