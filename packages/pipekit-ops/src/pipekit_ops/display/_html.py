"""`html`: the notebook view of an operator, drawn from its `OpInfo`.

A box per step, nested containers inside their parent, parallel branches
side by side. Each step folds open (a plain ``<details>``, so no JavaScript
is needed and GitHub and nbviewer show it) to its parameters, with the ones
that were set highlighted, and its fitted attributes. Edges between steps
carry their labels ("246 bands"). The text `summary` sits inside as the
fallback a viewer without styles shows instead.

`STYLE` and `chip` are the shared look; the carrier views of pipekit #410
are meant to use them too, so a carrier and the pipeline that made it look
alike.
"""

from __future__ import annotations

import html as _html
from typing import Any

from pipekit_ops.carriers import Signature
from pipekit_ops.display._record import OpInfo, inspect
from pipekit_ops.display._summary import _changes, _fitted, _grid, _params, summary


__all__ = ["STYLE", "chip", "html"]

#: Colours per theme, as CSS custom properties; `THEMES` is what the tests
#: check for contrast.
THEMES: dict[str, dict[str, str]] = {
    "light": {
        "--pk-fg": "#1f2328",
        "--pk-muted": "#57606a",
        "--pk-bg": "#ffffff",
        "--pk-box": "#f6f8fa",
        "--pk-line": "#d0d7de",
        "--pk-chip": "#eaeef2",
        "--pk-set": "#fff1c2",
        "--pk-set-fg": "#5c3c00",
        "--pk-fit": "#0b5cad",
        "--pk-change": "#7d4e00",
    },
    "dark": {
        "--pk-fg": "#e6edf3",
        "--pk-muted": "#9da7b3",
        "--pk-bg": "#0d1117",
        "--pk-box": "#161b22",
        "--pk-line": "#3d444d",
        "--pk-chip": "#262c36",
        "--pk-set": "#4b3a00",
        "--pk-set-fg": "#ffe08a",
        "--pk-fit": "#6cb6ff",
        "--pk-change": "#e3b341",
    },
}


def _variables(theme: str) -> str:
    return ";".join(f"{key}:{value}" for key, value in THEMES[theme].items())


STYLE = f"""
.pk-root{{{_variables("light")};color:var(--pk-fg);font:13px/1.4 system-ui,sans-serif}}
@media (prefers-color-scheme:dark){{.pk-root{{{_variables("dark")}}}}}
[data-jp-theme-light=false] .pk-root,.pk-root.pk-dark{{{_variables("dark")}}}
.pk-root .pk-fallback{{display:none}}
.pk-root .pk-view{{display:block;background:var(--pk-bg);padding:6px}}
.pk-root .pk-title{{font-weight:600;margin-bottom:4px}}
.pk-root .pk-title .pk-meta{{font-weight:400;color:var(--pk-muted)}}
.pk-root details{{border:1px solid var(--pk-line);border-radius:6px;
background:var(--pk-box);margin:2px 0;padding:2px 6px}}
.pk-root summary{{cursor:pointer;list-style-position:inside}}
.pk-root .pk-name{{font-weight:600}}
.pk-root .pk-type{{color:var(--pk-muted)}}
.pk-root .pk-chip{{display:inline-block;background:var(--pk-chip);color:var(--pk-fg);
border-radius:4px;padding:0 5px;margin-left:4px;font:12px ui-monospace,monospace}}
.pk-root .pk-changed .pk-chip.pk-shape{{color:var(--pk-change);font-weight:600}}
.pk-root .pk-fit{{color:var(--pk-fit);margin-left:4px}}
.pk-root .pk-doc{{margin-left:6px;color:var(--pk-fit);text-decoration:none}}
.pk-root .pk-group{{border-style:dashed}}
.pk-root .pk-row{{display:flex;gap:6px;align-items:flex-start}}
.pk-root .pk-row>*{{flex:1}}
.pk-root .pk-edge{{color:var(--pk-muted);font-size:12px;margin:0 0 0 14px}}
.pk-root .pk-edge details{{display:inline-block;border:0;background:none;padding:0}}
.pk-root table{{border-collapse:collapse;margin:4px 0;font-size:12px}}
.pk-root td,.pk-root th{{padding:1px 8px 1px 0;text-align:left;vertical-align:top}}
.pk-root th{{color:var(--pk-muted);font-weight:400}}
.pk-root tr.pk-set td{{background:var(--pk-set);color:var(--pk-set-fg)}}
.pk-root code{{font:12px ui-monospace,monospace;color:var(--pk-fg)}}
.pk-root .pk-copy{{border:0;background:none;color:var(--pk-muted);cursor:pointer;
padding:0 2px}}
.pk-root .pk-foot{{color:var(--pk-muted);margin-top:4px}}
""".strip()


def chip(text: str, kind: str = "") -> str:
    """A small rounded label, ``<span class="pk-chip">``, escaped."""
    classes = "pk-chip" + (f" pk-{kind}" if kind else "")
    return f'<span class="{classes}">{_esc(text)}</span>'


def html(op: Any, input_signature: Any = None) -> str:
    """The notebook view of ``op``: an HTML fragment with its own styles.

    Args:
        op: Any operator.
        input_signature: As for `inspect`.

    Returns:
        A ``<div>`` that holds its ``<style>``, the text `summary` as a
        fallback for viewers that strip styles, and the folding view, which
        the ``hidden`` attribute keeps out of sight until the styles show
        it.
    """
    info = inspect(op, input_signature)
    fallback = summary(op, input_signature, color=False)
    params, changed = _params(info)
    values, _ = _fitted(info)
    meta = [f"{params} params ({changed} set)"]
    if values:
        meta.append("fitted ✓")
    title = (
        f'<div class="pk-title">{_esc(info.type)} "{_esc(info.name)}" '
        f'<span class="pk-meta">· {_esc(" · ".join(meta))}</span>'
        f"{_doc(info)}</div>"
    )
    if info.children:
        # a root container's own settings (a Cache's store) come before its steps
        body = _param_table(info) + _fitted_table(info) + _children(info)
    else:
        body = _step(info)
    foot = _foot(info)
    return (
        f'<div class="pk-root"><style>{STYLE}</style>'
        f'<pre class="pk-fallback">{_esc(fallback)}</pre>'
        f'<div class="pk-view" hidden>{title}{body}{foot}</div></div>'
    )


def _children(info: OpInfo) -> str:
    """The steps inside a container: in order, or side by side when parallel."""
    # only a graph (or a subclass of one) names its outputs
    if info.type == "Graph" or info.outputs:
        return _graph(info)
    steps = [child for child in info.children if child.type != "Input"]
    if info.type != "Sequential" and len(steps) > 1:
        return '<div class="pk-row">' + "".join(_step(c) for c in steps) + "</div>"
    parts: list[str] = []
    for i, child in enumerate(steps):
        parts.append(_step(child))
        if i < len(steps) - 1:
            parts.append(_edge(child.out_sig))
    return "".join(parts)


def _graph(info: OpInfo) -> str:
    """A graph's nodes in layers: the nodes of one layer side by side."""
    depth: dict[str, int] = {}
    for child in info.children:
        parents = [depth[p] for p in child.parents if p in depth]
        depth[child.name] = 1 + max(parents) if parents else 0
    layers: dict[int, list[OpInfo]] = {}
    for child in info.children:
        layers.setdefault(depth[child.name], []).append(child)
    rows = []
    for level in sorted(layers):
        cells = "".join(_step(child) for child in layers[level])
        rows.append(f'<div class="pk-row">{cells}</div>')
    outs = ", ".join(f"{name} ← {src}" for name, src in info.outputs.items())
    rows.append(f'<div class="pk-edge">→ {_esc(outs)}</div>')
    return "".join(rows)


def _step(info: OpInfo) -> str:
    """One step as a folding box: its line, then its parameters and fitted state."""
    changed = " pk-changed" if _changes(info) else ""
    group = " pk-group" if info.children else ""
    head = (
        f'<span class="pk-name">{_esc(info.name)}</span> '
        f'<span class="pk-type">{_esc(info.type)}</span>'
        f"{_chips(info.out_sig)}"
    )
    if info.parents:
        head += f'<span class="pk-type"> ← {_esc(", ".join(info.parents))}</span>'
    if info.is_fitted:
        head += '<span class="pk-fit" title="fitted">● fitted</span>'
    head += _doc(info)
    inner = _param_table(info) + _fitted_table(info)
    if info.children:
        inner += _children(info)
    is_open = " open" if info.children else ""
    return (
        f'<details class="pk-step{group}{changed}"{is_open}>'
        f"<summary>{head}</summary>{inner}</details>"
    )


def _chips(sig: Any) -> str:
    """The carrier, shape, dtype, grid and units of a signature, as chips."""
    if not isinstance(sig, Signature):
        return "" if sig is None else chip(str(sig), "shape")
    shape = " ".join(name if n is None else f"{name}={n}" for name, n in sig.dims)
    parts = []
    if sig.carrier:
        parts.append(chip(sig.carrier, "carrier"))
    parts.append(chip(shape or "()", "shape"))
    if sig.dtype:
        parts.append(chip(sig.dtype, "dtype"))
    grid = _grid(sig)
    if grid != "?":
        parts.append(chip(grid, "grid"))
    units = sig.extras.get("units")
    if units:
        parts.append(chip(str(units), "units"))
    return "".join(parts)


def _param_table(info: OpInfo) -> str:
    """The parameters, set ones highlighted, each with a copyable path."""
    if not info.params:
        return ""
    rows = ["<tr><th>parameter</th><th>value</th><th></th><th></th></tr>"]
    for param in info.params:
        path = f"{info.path}.{param.name}" if info.path else param.name
        state = "set" if param.changed else "default"
        title = f' title="{_esc(param.description)}"' if param.description else ""
        rows.append(
            f'<tr class="pk-{state}"{title}>'
            f"<td><code>{_esc(param.name)}</code>{_copy(path)}</td>"
            f"<td><code>{_esc(repr(param.value))}</code></td>"
            f"<td>{_esc(param.annotation or '')}</td><td>{state}</td></tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def _fitted_table(info: OpInfo) -> str:
    """The fitted attributes with their shapes and dtypes."""
    if not info.fitted:
        return ""
    rows = ["<tr><th>fitted</th><th>shape</th><th>dtype</th></tr>"]
    for key, attr in info.fitted.items():
        shape = "(" + ", ".join("?" if n is None else str(n) for n in attr.shape)
        shape += ",)" if len(attr.shape) == 1 else ")"
        rows.append(
            f"<tr><td><code>{_esc(key)}</code></td><td>{_esc(shape)}</td>"
            f"<td>{_esc(attr.dtype or '?')}</td></tr>"
        )
    return "<table>" + "".join(rows) + "</table>"


def _edge(sig: Any) -> str:
    """The edge to the next step: its labels, when it carries some."""
    if not isinstance(sig, Signature) or not sig.labels:
        return '<div class="pk-edge">↓</div>'
    parts = []
    for dim, values in sig.labels.items():
        count = f"{len(values)} {dim}" + ("" if len(values) == 1 else "s")
        listed = ", ".join(str(v) for v in values)
        parts.append(
            f"<details><summary>{_esc(count)}</summary>"
            f"<code>{_esc(listed)}</code>{_copy(listed)}</details>"
        )
    return '<div class="pk-edge">↓ ' + " ".join(parts) + "</div>"


def _copy(text: str) -> str:
    """A copy button; without JavaScript the text is still there to select."""
    value = _esc(text)
    return (
        f'<button class="pk-copy" title="copy {value}" data-copy="{value}" '
        'onclick="navigator.clipboard&&navigator.clipboard.writeText('
        'this.dataset.copy)">⧉</button>'
    )


def _doc(info: OpInfo) -> str:
    """A ``?`` link to the operator's docs page, if it has one."""
    if not info.doc_url or not info.doc_url.startswith(("https://", "http://")):
        return ""
    return (
        f'<a class="pk-doc" href="{_esc(info.doc_url)}" target="_blank" '
        f'rel="noopener" title="documentation">?</a>'
    )


def _foot(info: OpInfo) -> str:
    """The input signature, fitted totals and hash, under the view."""
    parts = []
    if isinstance(info.in_sig, Signature):
        parts.append(f"in: {info.in_sig.format()}")
    values, nbytes = _fitted(info)
    if values:
        parts.append(f"fitted: {values:,} values, {nbytes:,} bytes")
    if info.hash:
        parts.append(f"hash {info.hash[:6]}…{info.hash[-2:]}")
    return f'<div class="pk-foot">{_esc(" · ".join(parts))}</div>' if parts else ""


def _esc(text: Any) -> str:
    return _html.escape(str(text), quote=True)
