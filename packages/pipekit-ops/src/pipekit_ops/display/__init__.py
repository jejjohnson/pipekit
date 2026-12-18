"""Printing operators and pipelines: one record, many printers.

`inspect` walks an operator tree once, carrying a signature through it, and
returns an `OpInfo` record (with `ParamInfo` for each parameter) that every
printer reads.
"""

from __future__ import annotations

from pipekit_ops.display._record import (
    OpInfo,
    ParamInfo,
    inspect,
)


__all__ = [
    "OpInfo",
    "ParamInfo",
    "inspect",
]
