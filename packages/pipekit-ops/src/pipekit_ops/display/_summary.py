"""`summary`: a Keras-style box table of any operator, drawn from its `OpInfo`.

One renderer for a leaf operator, a `Sequential`, a `Graph` and any other
container. The boxes are drawn with the standard library; when `rich` is
installed and the output is a terminal, it adds colour and nothing else, so
the text is the same either way.
"""

from __future__ import annotations

import sys
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any

from pipekit_ops.carriers import Signature
from pipekit_ops.display._record import OpInfo, inspect


__all__ = ["COLUMNS", "summary"]

#: every column `summary` can show, in order; the default shows them all
COLUMNS: tuple[str, ...] = (
    "carrier",
    "shape",
    "dtype",
    "grid",
    "units",
    "params",
    "fitted",
)

_HEADERS = {
    "carrier": "Carrier",
    "shape": "Shape",
    "dtype": "Dtype",
    "grid": "Grid",
    "units": "Units",
    "params": "Params",
    "fitted": "Fitted",
    "connected": "Connected to",
}
_NUMERIC = {"params", "fitted"}
_DTYPES = {
    "float16": "f16",
    "float32": "f32",
    "float64": "f64",
    "bfloat16": "bf16",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "complex64": "c64",
    "complex128": "c128",
    "f4": "f32",
    "f8": "f64",
}
_CONTAINERS = {"Sequential", "Graph"}


def _is_graph(info: OpInfo) -> bool:
    """Whether ``info`` is a `Graph` or a subclass: only graphs name outputs."""
    return info.type == "Graph" or bool(info.outputs)


def _is_container(info: OpInfo) -> bool:
    """Whether ``info`` is a `Sequential` or a `Graph` (or a subclass of one)."""
    return info.type in _CONTAINERS or _is_graph(info)


def summary(
    op: Any,
    input_signature: Any = None,
    *,
    expand_nested: bool = False,
    columns: Sequence[str] = COLUMNS,
    line_length: int | None = None,
    print_fn: Callable[[str], Any] | None = None,
    color: bool | None = None,
) -> str:
    """A Keras-style summary table of ``op``, its steps and their outputs.

    Each row is a step: its name and type, then what it gives (carrier,
    shape, dtype, grid and units), how many parameters it takes and how
    many values it has learned. A `Graph` adds a "Connected to" column and
    a row per output. The footer totals the operators, parameters (and how
    many were set), fitted values with their bytes, the backends and the
    pipeline hash.

    Args:
        op: Any operator.
        input_signature: As for `inspect`: a `Signature`, a registered
            carrier, ``{input name: signature}`` for a `Graph`, or ``None``
            to list the structure with unknown shapes (``?``).
        expand_nested: Open nested containers into a tree of their steps.
        columns: Which of `COLUMNS` to show, in order.
        line_length: Shrink the widest text columns (ending them in ``…``)
            until a line fits this many characters.
        print_fn: Called with each line, as Keras does; the table is
            returned either way.
        color: Colour the table with `rich`. ``None`` colours it when `rich`
            is installed and standard output is a terminal.

    Returns:
        The table, without colour unless ``color`` asked for it.

    Raises:
        ValueError: A column is not one of `COLUMNS`.
        pipekit_ops.QCError: A step's `compute_output_signature` found the
            input does not fit (`AssertSignature`); nothing runs.
    """
    unknown = [c for c in columns if c not in COLUMNS]
    if unknown:
        raise ValueError(
            f"summary: unknown column(s) {unknown}; choose from {COLUMNS}."
        )
    info = inspect(op, input_signature)
    is_graph = _is_graph(info)
    shown = [*columns, "connected"] if is_graph else list(columns)
    rows, outputs = _rows(info, expand_nested, shown)
    title = f'{info.type} "{info.name}"'
    first = "Node (type)" if is_graph else "Operator (type)"
    table = _draw([first, *(_HEADERS[c] for c in shown)], rows, outputs, shown)
    table = _fit(table, rows, outputs, shown, first, line_length)
    lines = [title, *table, *_footer(info)]
    if _use_color(color):
        lines = _colour(lines, rows)
    text = "\n".join(lines)
    if print_fn is not None:
        for line in lines:
            print_fn(line)
    return text


Row = tuple[list[str], bool]  # cells, and whether the step changed its signature


def _rows(info: OpInfo, expand: bool, shown: list[str]) -> tuple[list[Row], list[Row]]:
    """The body rows (and a graph's output rows) of the table."""
    if not _is_container(info) and not info.children:
        return [_row(info, _label(info), shown)], []
    rows: list[Row] = []

    def add(node: OpInfo, prefix: str, last: bool, depth: int) -> None:
        branch = "" if depth == 0 else ("└─ " if last else "├─ ")
        rows.append(_row(node, prefix + branch + _label(node, expand), shown))
        if not expand or not node.children:
            return
        inner = prefix + ("" if depth == 0 else ("   " if last else "│  "))
        for i, child in enumerate(node.children):
            add(child, inner, i == len(node.children) - 1, depth + 1)

    if _is_container(info):
        for child in info.children:
            add(child, "", True, 0)
    else:
        # a wrapper (Cache, ApplyAlong, …) keeps its own row, whose output
        # may differ from its children's, with them beneath it
        add(info, "", True, 0)
    outputs: list[Row] = []
    if _is_graph(info):
        by_name = {child.name: child for child in info.children}
        for name, source in info.outputs.items():
            node = by_name[source]
            cells, _ = _row(node, f"→ {name}", shown)
            cells[-1] = source
            outputs.append((cells, False))
    return rows, outputs


def _label(info: OpInfo, expand: bool = True) -> str:
    """``name (Type)``, with the number of operators inside a closed group."""
    label = f"{info.name} ({info.type})"
    if info.children and not expand and info.type != "Input":
        label += f" [{_count(info)[0]}]"
    return label


def _row(info: OpInfo, label: str, shown: list[str]) -> Row:
    """One row's cells, and whether the step changes its signature."""
    sig = info.out_sig
    cells = [label]
    for column in shown:
        cells.append(_cell(info, sig, column))
    return cells, _changes(info)


def _cell(info: OpInfo, sig: Any, column: str) -> str:
    """The text of one cell."""
    if column == "params":
        return "—" if info.type == "Input" else f"{_params(info)[0]:,}"
    if column == "fitted":
        values = _fitted(info)[0]
        if values is None:
            return "—"
        return f"{values:,}"
    if column == "connected":
        return ", ".join(info.parents) or "—"
    if sig is None:
        return "?"
    if not isinstance(sig, Signature):
        return str(sig) if column == "shape" else "?"
    if column == "carrier":
        return sig.carrier or "?"
    if column == "shape":
        return " ".join(name if n is None else f"{name}={n}" for name, n in sig.dims)
    if column == "dtype":
        return "?" if sig.dtype is None else _DTYPES.get(sig.dtype, sig.dtype)
    if column == "grid":
        return _grid(sig)
    units = sig.extras.get("units")
    return "?" if units is None else str(units) or "—"


def _grid(sig: Signature) -> str:
    """``extras["grid"]``, else the CRS and resolution, else ``?``."""
    extras = sig.extras
    if extras.get("grid"):
        return str(extras["grid"])
    parts = [str(extras[key]) for key in ("crs", "res") if extras.get(key) is not None]
    return " ".join(parts) or "?"


def _changes(info: OpInfo) -> bool:
    """Whether the step changes the shape, dtype, carrier or grid."""
    a, b = info.in_sig, info.out_sig
    if not (isinstance(a, Signature) and isinstance(b, Signature)):
        return False
    return (
        a.dims != b.dims
        or a.dtype != b.dtype
        or (a.carrier != b.carrier and None not in (a.carrier, b.carrier))
        or _grid(a) != _grid(b)
    )


def _count(info: OpInfo) -> tuple[int, int]:
    """Operators and nested groups under ``info`` (not counting itself)."""
    ops = groups = 0
    for child in info.children:
        if child.type == "Input":
            continue
        if child.children:
            groups += 1
            inner_ops, inner_groups = _count(child)
            ops += inner_ops
            groups += inner_groups
        else:
            ops += 1
    return ops, groups


def _params(info: OpInfo) -> tuple[int, int]:
    """Parameters in ``info`` and everything inside it, and how many were set."""
    total = len(info.params)
    changed = sum(param.changed for param in info.params)
    for child in info.children:
        inner, inner_changed = _params(child)
        total += inner
        changed += inner_changed
    return total, changed


def _fitted(info: OpInfo) -> tuple[int | None, int]:
    """Fitted values and bytes in ``info`` and inside it; ``None`` if none fit."""
    values: int | None = None
    nbytes = 0
    if info.is_fitted is not None or info.fitted:
        values = sum(attr.size or 0 for attr in info.fitted.values())
        nbytes = sum(attr.nbytes or 0 for attr in info.fitted.values())
    for child in info.children:
        inner, inner_bytes = _fitted(child)
        if inner is not None:
            values = (values or 0) + inner
            nbytes += inner_bytes
    return values, nbytes


def _footer(info: OpInfo) -> list[str]:
    """The totals under the table."""
    if _is_container(info) or info.children:
        ops, groups = _count(info)
    else:
        ops, groups = 1, 0
    params, changed = _params(info)
    parts = [
        f"Operators: {ops:,}" + (f" in {_plural(groups, 'group')}" if groups else "")
    ]
    parts.append(f"Params: {params:,} ({changed:,} set)")
    values, nbytes = _fitted(info)
    if values:
        parts.append(f"Fitted: {_plural(values, 'value')} ({_bytes(nbytes)})")
    elif any(node.is_fitted for node in info.walk()):
        # learned state that is not an array (a wrapped estimator)
        parts.append("Fitted: yes")
    elif values is not None:
        parts.append("Fitted: not yet")
    lines = [" " + "   ".join(parts)]
    backends = sorted({b for node in info.walk() for b in node.backends or ()})
    tail = []
    if backends:
        tail.append(f"Backends: {', '.join(backends)}")
    if info.hash:
        tail.append(f"Hash: {info.hash[:6]}…{info.hash[-2:]}")
    if tail:
        lines.append(" " + "   ".join(tail))
    return lines


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def _bytes(n: int) -> str:
    """``475 KiB``-style sizes."""
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:,.1f} {unit}"
        size /= 1024
    return f"{size:,.1f} GiB"  # pragma: no cover - the loop always returns


def width(text: str) -> int:
    """How many terminal columns ``text`` takes: wide characters take two.

    Examples:
        >>> width("ppm·m"), width("m s⁻¹"), width("雨")
        (5, 5, 2)
    """
    total = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        total += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return total


def _pad(text: str, size: int, right: bool = False) -> str:
    gap = " " * (size - width(text))
    return gap + text if right else text + gap


def _draw(
    headers: list[str], rows: list[Row], outputs: list[Row], shown: list[str]
) -> list[str]:
    """The box-drawn table: heavy header, light body, outputs under a rule."""
    every = [cells for cells, _ in rows + outputs]
    sizes = [
        max([width(headers[i]), *(width(cells[i]) for cells in every)])
        for i in range(len(headers))
    ]
    numeric = [False, *(column in _NUMERIC for column in shown)]

    def line(left: str, fill: str, mid: str, right: str) -> str:
        return left + mid.join(fill * (n + 2) for n in sizes) + right

    def cells(values: list[str], edge: str = "│") -> str:
        inner = edge.join(
            f" {_pad(v, n, num)} "
            for v, n, num in zip(values, sizes, numeric, strict=True)
        )
        return edge + inner + edge

    out = [line("┏", "━", "┳", "┓"), cells(headers, "┃"), line("┡", "━", "╇", "┩")]
    out += [cells(values) for values, _ in rows]
    if outputs:
        out.append(line("├", "─", "┼", "┤"))
        out += [cells(values) for values, _ in outputs]
    out.append(line("└", "─", "┴", "┘"))
    return out


def _fit(
    table: list[str],
    rows: list[Row],
    outputs: list[Row],
    shown: list[str],
    first: str,
    line_length: int | None,
) -> list[str]:
    """``table`` redrawn with its text columns shortened to ``line_length``."""
    if line_length is None or width(table[0]) <= line_length:
        return table
    headers = [first, *(_HEADERS[c] for c in shown)]
    shrinkable = [0, *(i + 1 for i, c in enumerate(shown) if c not in _NUMERIC)]
    every = [cells for cells, _ in rows + outputs]
    limits = {
        i: max([width(headers[i]), *(width(c[i]) for c in every)]) for i in shrinkable
    }
    over = width(table[0]) - line_length
    floor = {i: max(4, width(headers[i])) for i in shrinkable}
    while over > 0:
        left = [i for i in shrinkable if limits[i] > floor[i]]
        if not left:
            break  # nothing left to shorten
        widest = max(left, key=lambda i: limits[i])
        limits[widest] -= 1
        over -= 1

    def cut(cells: list[str]) -> list[str]:
        return [
            _shorten(c, limits[i]) if i in limits else c for i, c in enumerate(cells)
        ]

    return _draw(
        headers,
        [(cut(c), changed) for c, changed in rows],
        [(cut(c), changed) for c, changed in outputs],
        shown,
    )


def _shorten(text: str, size: int) -> str:
    """``text`` cut to ``size`` columns, ending in ``…`` when cut."""
    if width(text) <= size:
        return text
    kept = ""
    for char in text:
        if width(kept + char) > size - 1:
            break
        kept += char
    return kept + "…"


def _use_color(color: bool | None) -> bool:
    """Whether to colour: asked for, or `rich` installed and writing to a terminal."""
    if color is False:
        return False
    try:
        import rich  # noqa: F401
    except ImportError:
        return False
    if color:
        return True
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _colour(lines: list[str], rows: list[Row]) -> list[str]:
    """``lines`` with ANSI colour from `rich`: dim rules, amber changed steps."""
    from rich.console import Console
    from rich.text import Text

    console = Console(force_terminal=True, color_system="standard", width=10**6)
    body = 4  # title, top rule, header, header rule
    changed = {body + i for i, (_, flag) in enumerate(rows) if flag}

    def styled(index: int, line: str) -> str:
        text = Text(line)
        if index == 0:
            text.stylize("bold")
        elif index in changed:
            text.stylize("yellow")
        elif line[:1] in "┏┡├└" or index == 2:
            text.stylize("dim" if index != 2 else "bold")
        with console.capture() as capture:
            console.print(text, end="", soft_wrap=True, highlight=False)
        return capture.get()

    return [styled(i, line) for i, line in enumerate(lines)]
