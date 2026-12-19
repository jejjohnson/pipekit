"""Printing operators and pipelines: one record, many printers.

`inspect` walks an operator tree once, carrying a signature through it, and
returns an `OpInfo` record (with `ParamInfo` for each parameter) that every
printer reads. `summary` draws it as a Keras-style box table; it is what
`Operator.summary` prints.
"""

from __future__ import annotations

from pipekit_ops.core._operator import PRINTERS
from pipekit_ops.display._record import (
    OpInfo,
    ParamInfo,
    inspect,
)
from pipekit_ops.display._summary import (
    COLUMNS,
    summary,
)


PRINTERS["summary"] = summary

__all__ = [
    "COLUMNS",
    "OpInfo",
    "ParamInfo",
    "inspect",
    "summary",
]
