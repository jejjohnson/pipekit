"""The text forms of an operator: the IPython repr, `card` and `set_display`.

`pretty` prints a pipeline across lines the way PyTorch prints a module,
each step under its name; `card` lists every parameter of every operator in
a tree. Both read the `OpInfo` record, so they agree with `summary`.
"""

from __future__ import annotations

from typing import Any

from pipekit_ops.core import Graph, Operator
from pipekit_ops.core._operator import DISPLAY, changed_settings
from pipekit_ops.display._record import OpInfo, inspect


__all__ = ["card", "pretty", "set_display"]

_STYLES = ("text", "html")


def set_display(
    *, changed_only: bool | None = None, style: str | None = None
) -> dict[str, Any]:
    """Change how operators print, everywhere; returns the settings before.

    Args:
        changed_only: ``True`` (the default) shows only the settings that
            differ from their defaults in a repr, as scikit-learn does;
            ``False`` shows every setting, the repr of pipekit before 0.5.
        style: ``"html"`` (the default) lets a notebook draw an operator's
            HTML view; ``"text"`` makes it print the text form instead.

    Returns:
        The settings as they were, so a caller can put them back with
        ``set_display(**before)``.

    Raises:
        ValueError: ``style`` is neither ``"text"`` nor ``"html"``.

    Example:
        >>> from pipekit_ops import set_display
        >>> before = set_display(changed_only=False)
        >>> set_display(**before)["changed_only"]
        False
    """
    if style is not None and style not in _STYLES:
        raise ValueError(f"set_display: style must be one of {_STYLES}, got {style!r}.")
    before = dict(DISPLAY)
    if changed_only is not None:
        DISPLAY["changed_only"] = bool(changed_only)
    if style is not None:
        DISPLAY["style"] = style
    return before


def pretty(op: Operator) -> str:
    """``op`` across lines: each step under its name, nested steps indented.

    A step that has learned its state is marked ``# fitted ✓``. A leaf
    operator prints as its one-line repr.

    Example:
        >>> from pipekit_ops import Identity, Sequential
        >>> print(pretty(Sequential({"a": Identity(), "b": Identity()})))
        Sequential(
          (a): Identity()
          (b): Identity()
        )
    """
    return "\n".join(_pretty(op, inspect(op), 0))


def _pretty(op: Operator, info: OpInfo, depth: int) -> list[str]:
    """The lines of ``op`` at an indent of ``depth`` levels."""
    if not info.children:
        return [repr(op) + _mark(info)]
    pad = "  " * (depth + 1)
    lines = [_head(op) + "("]
    for key, value in _own_settings(op).items():
        lines.append(f"{pad}{key}={value!r},")
    if isinstance(op, Graph):
        nodes = [child for child in info.children if child.type != "Input"]
        for child, node in zip(nodes, op._order, strict=True):
            assert node.operator is not None  # guaranteed by Graph's sort
            inner = _pretty(node.operator, child, depth + 1)
            inner[-1] += f"  # ← {', '.join(child.parents)}"
            lines.append(f"{pad}({child.name}): {inner[0]}")
            lines.extend(inner[1:])
        outs = ", ".join(f"{name}={src}" for name, src in info.outputs.items())
        lines.append(f"{pad}→ {outs}")
    else:
        children = list(op.named_children().values())
        for child, child_info in zip(children, info.children, strict=True):
            inner = _pretty(child, child_info, depth + 1)
            lines.append(f"{pad}({child_info.name}): {inner[0]}")
            lines.extend(inner[1:])
    lines.append("  " * depth + ")" + _mark(info))
    return lines


def _head(op: Operator) -> str:
    """The type, and an explicit name, on the first line of a container."""
    explicit = op.__dict__.get("_explicit_name")
    return type(op).__name__ if explicit is None else f"{type(op).__name__}[{explicit}]"


def _own_settings(op: Operator) -> dict[str, Any]:
    """A container's own settings, nested operators left out, changed only."""
    if isinstance(op, Graph) or type(op).__name__ == "Sequential":
        return {}
    config = op.get_config()
    children = {id(child) for child in op.children()}
    own = {
        key: value
        for key, value in config.items()
        if id(getattr(op, key, None)) not in children and not _is_state(value)
    }
    if DISPLAY["changed_only"]:
        changed = changed_settings(op, own)
        own = {key: value for key, value in own.items() if key in changed}
    return own


def _is_state(value: Any) -> bool:
    """Whether ``value`` is, or holds, a nested operator's state record."""
    if isinstance(value, dict):
        return {"module", "class", "config"} <= set(value) or any(
            _is_state(v) for v in value.values()
        )
    if isinstance(value, list | tuple):
        return any(_is_state(v) for v in value)
    return False


def _mark(info: OpInfo) -> str:
    """``  # fitted ✓`` for a step that has learned its state."""
    return "  # fitted ✓" if info.is_fitted and not info.children else ""


def card(op: Operator) -> str:
    """Every parameter of ``op`` and of every operator inside it.

    Each operator gets a header (its path, type, module and backends), a
    line per parameter (name, type, value, ``default`` or ``set``, and its
    docstring description), and its fitted attributes with their shapes.

    Example:
        >>> from pipekit_ops import Identity
        >>> print(card(Identity()))
        identity (Identity)  pipekit_ops
          no parameters
    """
    info = inspect(op)
    blocks = [_card(node, op if node is info else None) for node in info.walk()]
    return "\n".join(line for block in blocks if block for line in block)


def _card(info: OpInfo, op: Operator | None) -> list[str]:
    """The lines of one operator's card."""
    if info.type == "Input":
        return []
    label = info.path or info.name
    head = f"{label} ({info.type})  {info.module}"
    if info.backends:
        head += f"  backends: {', '.join(info.backends)}"
    lines = [head]
    if info.doc_url:
        lines.append(f"  docs: {info.doc_url}")
    rows = [
        (
            p.name,
            p.annotation or "",
            f"= {p.value!r}",
            "set" if p.changed else "default",
            p.description or "",
        )
        for p in info.params
    ]
    if rows:
        sizes = [max(len(row[i]) for row in rows) for i in range(4)]
        for row in rows:
            cells = [row[i].ljust(sizes[i]) for i in range(4)]
            text = "  " + "  ".join(cells)
            lines.append((text + ("  " + row[4] if row[4] else "")).rstrip())
    elif not info.children:
        lines.append("  no parameters")
    if info.fitted:
        names = max(len(key) for key in info.fitted)
        for i, (key, attr) in enumerate(info.fitted.items()):
            shape = "(" + ", ".join("?" if n is None else str(n) for n in attr.shape)
            shape += ",)" if len(attr.shape) == 1 else ")"
            size = f"  {attr.size:,} values" if attr.size else ""
            prefix = "  fitted  " if i == 0 else "          "
            lines.append(f"{prefix}{key.ljust(names)}  {shape} {attr.dtype}{size}")
    elif info.is_fitted is False:
        lines.append("  fitted  not yet")
    return lines
