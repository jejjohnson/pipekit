"""Printing operators and pipelines: one record, many printers.

`inspect` walks an operator tree once, carrying a signature through it, and
returns an `OpInfo` record (with `ParamInfo` for each parameter) that every
printer reads. `summary` draws it as a Keras-style box table (what
`Operator.summary` prints), `pretty` as the nested text IPython shows, and
`card` lists every parameter; `set_display` switches the repr between
changed-only (the default) and every setting.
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
from pipekit_ops.display._text import (
    card,
    pretty,
    set_display,
)


PRINTERS["summary"] = summary
PRINTERS["pretty"] = pretty
PRINTERS["card"] = card

__all__ = [
    "COLUMNS",
    "OpInfo",
    "ParamInfo",
    "card",
    "inspect",
    "pretty",
    "set_display",
    "summary",
]
