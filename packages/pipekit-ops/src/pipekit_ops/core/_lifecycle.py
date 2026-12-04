"""`opened`, which sets up the operators of a pipeline for a run and tears them down.

An operator that holds a resource for a run (a signal handler, a clock, an open
file) overrides `Operator.open` and `Operator.close`. `opened` walks the
pipeline once with `Operator.children`, opens each operator, parents before
children and in the order they run, and on exit closes those that opened, in
reverse. Calling an operator outside `opened` works as it always has.

See the pipekit-ops design, ``roadmap.md`` phase P9.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

from pipekit_ops.core._operator import Operator
from pipekit_ops.core._stop import Stop


__all__ = ["opened"]


@contextlib.contextmanager
def opened(op: Operator) -> Iterator[Operator]:
    """Open ``op`` and every operator inside it; close them when the block ends.

    The operators are opened depth-first, each before its children, in the
    order they run, and each instance once, even when it sits in two places
    of a `Graph`. If an `Operator.open` raises, those already opened are closed
    with ``ok=False`` and the error propagates. On exit every opened operator
    is closed, newest first: with ``ok=True`` after a clean exit or a `Stop`
    that is ``resumable`` or ``complete``, and with ``ok=False`` after any
    other exception. Every operator is closed even when an earlier close
    raises, a `KeyboardInterrupt` or `SystemExit` included; the first such
    error then propagates, or, if the block itself raised, is added as a
    note on that error.

    Under `Map` with a thread or process executor, the operators are opened in
    the calling process only.

    Args:
        op: The pipeline to run.

    Yields:
        ``op`` itself.

    Raises:
        Exception: Whatever an `Operator.open` or `Operator.close` raises.

    Example:
        >>> from pipekit_ops import Identity, Operator, Sequential, opened
        >>> class Clock(Operator):
        ...     def __init__(self, name):
        ...         self.name = name
        ...     def open(self):
        ...         print("open", self.name)
        ...     def close(self, ok):
        ...         print("close", self.name, ok)
        ...     def _apply(self, x):
        ...         return x
        >>> pipe = Sequential([Clock("a"), Identity(), Clock("b")])
        >>> with opened(pipe):
        ...     pipe(1)
        open a
        open b
        1
        close b True
        close a True
    """
    done: list[Operator] = []
    try:
        for each in _in_run_order(op):
            each.open()
            done.append(each)
    except BaseException as exc:
        _close_all(done, ok=False, raised=exc)
        raise
    try:
        yield op
    except Stop as stop:
        _close_all(done, ok=stop.resumable or stop.complete, raised=stop)
        raise
    except BaseException as exc:
        _close_all(done, ok=False, raised=exc)
        raise
    _close_all(done, ok=True, raised=None)


def _in_run_order(op: Operator) -> list[Operator]:
    """``op`` and its descendants, each before its children, each once."""
    order: list[Operator] = []
    seen: set[int] = set()

    def visit(each: Operator) -> None:
        if id(each) in seen:
            return
        seen.add(id(each))
        order.append(each)
        for child in each.children():
            visit(child)

    visit(op)
    return order


def _close_all(done: list[Operator], *, ok: bool, raised: BaseException | None) -> None:
    """Close ``done`` newest first; raise the first close error, or note it."""
    first: BaseException | None = None
    for each in reversed(done):
        try:
            each.close(ok)
        except BaseException as exc:  # a Ctrl-C in one close still closes the rest
            if first is None:
                first = exc
    if first is None:
        return
    if raised is None:
        raise first
    raised.add_note(f"closing an operator also raised {type(first).__name__}: {first}")
