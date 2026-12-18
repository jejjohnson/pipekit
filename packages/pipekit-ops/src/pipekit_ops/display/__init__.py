"""Printing operators and pipelines: one record, many printers.

`inspect` walks an operator tree once, carrying a signature through it, and
returns an `OpInfo` record (with `ParamInfo` for each parameter) that every
printer reads. `summary` draws it as a Keras-style box table (what
`Operator.summary` prints), `pretty` as the nested text IPython shows, and
`card` lists every parameter, `html` draws the notebook view, and `plot`
draws a diagram (SVG, Mermaid or DOT);
`set_display` switches the repr between changed-only (the default) and every
setting, and the notebook between the HTML view and text.
"""

from __future__ import annotations

from pipekit_ops.core._operator import PRINTERS
from pipekit_ops.display._html import (
    STYLE,
    chip,
    html,
)
from pipekit_ops.display._plot import plot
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
PRINTERS["html"] = html

__all__ = [
    "COLUMNS",
    "STYLE",
    "OpInfo",
    "ParamInfo",
    "card",
    "chip",
    "html",
    "inspect",
    "plot",
    "pretty",
    "set_display",
    "summary",
]
