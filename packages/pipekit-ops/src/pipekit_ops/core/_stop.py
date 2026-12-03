"""`Stop`, the exception an operator raises to end the loop around it.

`Stop` subclasses `BaseException`, as `KeyboardInterrupt` and `GeneratorExit`
do, so it passes through every ``except Exception`` in the stack: `Map` does
not collect it as a failed item, and `Try` and `Retry` catch it only when
their ``on`` lists `Stop` or `BaseException`. A loop that honours it (`Until`
here; ``Cycle`` and ``Recurrence`` in pipekit-cycle) records it and returns
its carrier.

See the pipekit-ops design, ``roadmap.md`` phase P8.
"""

from __future__ import annotations

from typing import Any


__all__ = ["Stop"]


class Stop(BaseException):
    """Ends the loop around the operator that raises it.

    Neither flag means the state diverged: an operator that finds a bad
    state raises an ordinary exception instead.

    Args:
        reason: Why, in words, for a log or a run record.
        carrier: The carrier at the point of the stop, which the loop returns.
        resumable: The state is good and the run may be continued from it,
            for example when a wall-clock budget ran out.
        complete: The run has reached what it was for and ends early, for
            example when a spin-up reached a steady state.

    Attributes:
        reason: As given.
        carrier: As given.
        resumable: As given.
        complete: As given.

    Examples:
        >>> from pipekit_ops import Lambda, Stop, Until
        >>> def step(x):
        ...     if x > 100:
        ...         raise Stop("past 100", x, resumable=True)
        ...     return 2 * x
        >>> loop = Until(Lambda(step), Lambda(lambda x: False), max_iter=50)
        >>> loop(1)
        128
        >>> loop.stop.reason, loop.stop.resumable, loop.stop.complete
        ('past 100', True, False)

        It is not an `Exception`, so ``except Exception`` lets it through:

        >>> issubclass(Stop, Exception)
        False
    """

    def __init__(
        self,
        reason: str,
        carrier: Any = None,
        *,
        resumable: bool = False,
        complete: bool = False,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.carrier = carrier
        self.resumable = resumable
        self.complete = complete

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle by constructor arguments, so the keyword flags survive."""
        return (
            _rebuild_stop,
            (type(self), self.reason, self.carrier, self.resumable, self.complete),
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.reason!r}, carrier={self.carrier!r}, "
            f"resumable={self.resumable}, complete={self.complete})"
        )


def _rebuild_stop(
    cls: type[Stop], reason: str, carrier: Any, resumable: bool, complete: bool
) -> Stop:
    """Unpickle a `Stop`: call ``cls`` with the keyword flags."""
    return cls(reason, carrier, resumable=resumable, complete=complete)
