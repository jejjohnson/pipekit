"""`plot`: a diagram of an operator tree, drawn from its `OpInfo`.

The equivalent of Keras's ``plot_model(show_shapes=True)``. Each step is a
box with its name, its type and its in and out signatures, and the arrows
follow the real wiring of a `Graph`, fan-in included. Three outputs:

- ``"svg"``: drawn here with a small layered layout, so no Graphviz install
  is needed;
- ``"mermaid"``: text that mkdocs and GitHub render;
- ``"dot"``: for people who already have Graphviz.

A box whose step changes the shape, dtype, carrier or grid gets an amber
border, as the summary marks it. With ``expand_nested=True`` a container
opens into a dashed cluster of its steps.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from typing import Any

from pipekit_ops.carriers import Signature
from pipekit_ops.display._record import OpInfo, inspect
from pipekit_ops.display._summary import _DTYPES, _changes, _count, _grid, width


__all__ = ["plot"]

_FORMATS = ("svg", "mermaid", "dot")


def plot(
    op: Any,
    input_signature: Any = None,
    *,
    to: str = "svg",
    expand_nested: bool = False,
) -> str:
    """Draw ``op`` as a diagram of boxes and arrows.

    Args:
        op: An operator, `Sequential` or `Graph`, or an `OpInfo` record.
        input_signature: The signature fed in, carried through the tree as
            `inspect` does; a `Graph` takes a dict by input name. Without
            one, the boxes show ``?`` for the signatures.
        to: ``"svg"`` (an ``<svg>`` element), ``"mermaid"`` (a
            ``flowchart``) or ``"dot"`` (a Graphviz ``digraph``).
        expand_nested: Open each nested container into a dashed cluster of
            its steps instead of one box.

    Returns:
        The diagram, as text.

    Raises:
        ValueError: When ``to`` is not one of the three formats.

    Example:
        >>> import pipekit_ops as pk
        >>> pipe = pk.Sequential({"a": pk.Identity(), "b": pk.Identity()})
        >>> print(pk.plot(pipe, to="mermaid").splitlines()[0])
        flowchart TB
    """
    if to not in _FORMATS:
        raise ValueError(f"plot: to must be one of {_FORMATS}, not {to!r}")
    info = op if isinstance(op, OpInfo) else inspect(op, input_signature)
    diagram = _diagram(info, expand_nested)
    if to == "mermaid":
        return _mermaid(diagram)
    if to == "dot":
        return _dot(diagram)
    return _svg(diagram, layout(diagram))


# --- the diagram: boxes, arrows and clusters ---------------------------------


@dataclass
class Box:
    """One box of the diagram."""

    id: str
    name: str
    type: str
    lines: list[str]
    kind: str = "step"  # "step", "input" or "output"
    changes: bool = False
    cluster: str | None = None


@dataclass
class Cluster:
    """A container opened into its steps."""

    id: str
    name: str
    type: str
    parent: str | None = None


@dataclass
class Diagram:
    """Boxes, arrows ``(source, target)`` and clusters, in drawing order."""

    title: str
    boxes: dict[str, Box] = field(default_factory=dict)
    edges: list[tuple[str, str]] = field(default_factory=list)
    clusters: dict[str, Cluster] = field(default_factory=dict)


def _diagram(info: OpInfo, expand: bool) -> Diagram:
    """Turn the record into boxes and arrows."""
    diagram = Diagram(title=f"{info.name} ({info.type})")
    if _is_graph(info):
        _add_graph(diagram, info, None, [], expand)
    elif _is_chain(info):
        _add_chain(diagram, info, None, [], expand)
    elif info.children:
        _add_parallel(diagram, info, None, [], expand)
    else:
        _add_box(diagram, info, None)
    diagram.edges = list(dict.fromkeys(diagram.edges))
    return diagram


def _is_graph(info: OpInfo) -> bool:
    """Whether ``info`` is a `Graph` or a subclass of one."""
    return info.kind == "graph"


def _is_chain(info: OpInfo) -> bool:
    """Whether ``info`` is a `Sequential` or a subclass of one."""
    return info.kind == "sequential"


def _add(
    diagram: Diagram,
    info: OpInfo,
    cluster: str | None,
    feeds: list[str],
    expand: bool,
    groups: list[list[str]] | None = None,
) -> list[str]:
    """Add ``info`` fed by ``feeds``; return the boxes its output leaves.

    ``groups`` splits ``feeds`` by parent, for a nested graph whose inputs
    each take one of them.
    """
    if expand and info.children and info.type != "Input":
        cid = _id(diagram, info.path, "c")
        diagram.clusters[cid] = Cluster(cid, info.name, info.type, cluster)
        if _is_graph(info):
            return _add_graph(diagram, info, cid, feeds, expand, groups)
        if _is_chain(info):
            return _add_chain(diagram, info, cid, feeds, expand)
        return _add_parallel(diagram, info, cid, feeds, expand)
    box = _add_box(diagram, info, cluster)
    diagram.edges.extend((source, box) for source in feeds)
    return [box]


def _add_box(diagram: Diagram, info: OpInfo, cluster: str | None) -> str:
    box = _id(diagram, info.path or info.name, "n")
    lines = []
    if info.type != "Input":
        lines.append(f"in   {_sig(info.in_sig)}")
    lines.append(f"out  {_sig(info.out_sig)}")
    title_type = info.type
    if info.children and info.type != "Input":
        ops = _count(info)[0]
        title_type += f" · {ops} op{'s' if ops != 1 else ''}"
    diagram.boxes[box] = Box(
        box,
        info.name,
        title_type,
        lines,
        "input" if info.type == "Input" else "step",
        _changes(info),
        cluster,
    )
    return box


def _add_parallel(
    diagram: Diagram, info: OpInfo, cluster: str | None, feeds: list[str], expand: bool
) -> list[str]:
    """A container other than `Sequential` or `Graph` (a `Fanout`, a `Cache`):
    each child takes the same input, side by side, and none feeds another."""
    leaves: list[str] = []
    for child in info.children:
        leaves.extend(_add(diagram, child, cluster, feeds, expand))
    return leaves


def _add_chain(
    diagram: Diagram, info: OpInfo, cluster: str | None, feeds: list[str], expand: bool
) -> list[str]:
    for child in info.children:
        feeds = _add(diagram, child, cluster, feeds, expand)
    return feeds


def _add_graph(
    diagram: Diagram,
    info: OpInfo,
    cluster: str | None,
    feeds: list[str],
    expand: bool,
    groups: list[list[str]] | None = None,
) -> list[str]:
    leaves: dict[str, list[str]] = {}
    inputs = [child for child in info.children if child.type == "Input"]
    for child in info.children:
        if child.type == "Input":
            if cluster is None:
                leaves[child.name] = [_add_box(diagram, child, None)]
            elif groups is not None and len(groups) == len(inputs):
                # a nested graph takes its parents in its inputs' order
                leaves[child.name] = list(groups[inputs.index(child)])
            else:
                leaves[child.name] = list(feeds)
            continue
        parts = [leaves.get(parent, []) for parent in child.parents]
        sources = [box for part in parts for box in part]
        leaves[child.name] = _add(diagram, child, cluster, sources, expand, parts)
    ends = [box for name in info.outputs.values() for box in leaves.get(name, [])]
    if cluster is None:
        for out_name, source in info.outputs.items():
            box = _id(
                diagram, f"{info.path}.{out_name}" if info.path else out_name, "o"
            )
            out_sig = next(
                (c.out_sig for c in info.children if c.name == source),
                None,
            )
            diagram.boxes[box] = Box(
                box, out_name, "Output", [f"out  {_sig(out_sig)}"], "output"
            )
            diagram.edges.extend((end, box) for end in leaves.get(source, []))
        return []
    return list(dict.fromkeys(ends))


def _id(diagram: Diagram, path: str, prefix: str) -> str:
    """A node id that Mermaid, DOT and SVG all accept, unique in ``diagram``.

    Paths that differ only in punctuation (``a-b`` and ``a_b``) get a
    numbered suffix rather than one id.
    """
    base = prefix + "_" + "".join(c if c.isalnum() else "_" for c in path)
    taken = diagram.boxes.keys() | diagram.clusters.keys()
    found, n = base, 1
    while found in taken:
        n += 1
        found = f"{base}_{n}"
    return found


def _sig(sig: Any) -> str:
    """``GeoSwath (band=285, row=1280, col=1242) f32 · swath · L``."""
    if sig is None:
        return "?"
    if not isinstance(sig, Signature):
        return str(sig)
    dims = ", ".join(name if n is None else f"{name}={n}" for name, n in sig.dims)
    parts = [f"({dims})"]
    if sig.carrier:
        parts.insert(0, sig.carrier)
    if sig.dtype is not None:
        parts.append(_DTYPES.get(sig.dtype, sig.dtype))
    text = " ".join(parts)
    grid = _grid(sig)
    if grid != "?":
        text += f" · {grid}"
    units = sig.extras.get("units")
    if units:
        text += f" · {units}"
    return text


# --- layered layout -----------------------------------------------------------

_CHAR = 7.0  # px per character of the 12 px monospace text
_LINE = 16.0
_PAD = 10.0
_GAP_X = 28.0
_GAP_Y = 44.0
_BAND = 22.0  # a cluster frame's top: its label and padding
_FRAME = 8.0


@dataclass
class Layout:
    """Where each box sits, and the polyline each arrow follows."""

    boxes: dict[str, tuple[float, float, float, float]]  # x, y, w, h
    edges: list[list[tuple[float, float]]]
    layers: list[list[str]]
    frames: dict[str, tuple[float, float, float, float]]
    width: float
    height: float


def layout(diagram: Diagram) -> Layout:
    """Lay the diagram out top to bottom in layers.

    A box sits one layer below the lowest box that feeds it. Arrows that
    skip layers pass through invisible waypoints, and each layer is ordered
    by the mean position of its neighbours (a few sweeps down and up), which
    removes the crossings a pipeline usually has.
    """
    ids = list(diagram.boxes)
    parents: dict[str, list[str]] = {i: [] for i in ids}
    for source, target in diagram.edges:
        parents[target].append(source)
    layer: dict[str, int] = {}
    for i in ids:  # boxes are added in topological order
        layer[i] = 1 + max((layer[p] for p in parents[i]), default=-1)

    # waypoints for arrows that skip layers
    chains: list[list[str]] = []
    up: dict[str, list[str]] = {i: [] for i in ids}
    for n, (source, target) in enumerate(diagram.edges):
        chain = [source]
        for k in range(layer[source] + 1, layer[target]):
            way = f"~{n}_{k}"
            layer[way] = k
            up[way] = [chain[-1]]
            chain.append(way)
        up[target].append(chain[-1])
        chain.append(target)
        chains.append(chain)
    down: dict[str, list[str]] = {i: [] for i in layer}
    for child, sources in up.items():
        for source in sources:
            down[source].append(child)

    depth = 1 + max(layer.values(), default=0)
    layers: list[list[str]] = [[] for _ in range(depth)]
    for i in layer:  # insertion order: the record's order
        layers[layer[i]].append(i)
    cluster_of = {
        i: _chain(diagram, diagram.boxes[i].cluster) if i in diagram.boxes else ()
        for i in layer
    }
    best: list[list[str]] = []
    fewest = -1
    for start in (layers, [row[::-1] for row in layers]):
        order = _order([list(row) for row in start], up, down, cluster_of)
        crossings = _crossings(order, down)
        if fewest < 0 or crossings < fewest:
            best, fewest = order, crossings
    layers = _exact(best, down, cluster_of, fewest) or best if fewest else best

    size = {
        i: _size(diagram.boxes[i]) if i in diagram.boxes else (0.0, 0.0) for i in layer
    }
    rows = [max((size[i][1] for i in row), default=0.0) for row in layers]
    centre: dict[str, float] = {}
    for k, row in enumerate(layers):
        wanted = []
        for i in row:
            above = [centre[p] for p in up[i] if p in centre]
            wanted.append(sum(above) / len(above) if above else 0.0)
        # keep the order, push right to make room, then centre the row
        placed: list[float] = []
        for n, i in enumerate(row):
            x = wanted[n]
            if placed:
                prev = row[n - 1]
                least = (
                    placed[-1]
                    + (size[prev][0] + size[i][0]) / 2
                    + _gap(prev, i, cluster_of)
                )
                x = max(x, least)
            placed.append(x)
        if k and placed and any(up[i] for i in row):
            # shift the row so its boxes sit, on average, under their parents
            moved = [w - p for w, p in zip(wanted, placed, strict=True)]
            shift = sum(moved) / len(moved)
            placed = [p + shift for p in placed]
        for i, x in zip(row, placed, strict=True):
            centre[i] = x
    # place everything so nothing is left of the margin
    left = min((centre[i] - size[i][0] / 2 for i in layer), default=0.0)
    margin = 16.0
    boxes: dict[str, tuple[float, float, float, float]] = {}
    points: dict[str, tuple[float, float, float]] = {}  # x, top, bottom
    # room above and below each layer for the cluster frames that open or close
    spans = _spans(diagram, layer)
    opens = [sum(1 for lo, _ in spans.values() if lo == k) for k in range(depth)]
    closes = [sum(1 for _, hi in spans.values() if hi == k) for k in range(depth)]
    y = margin + 28.0 + _BAND * opens[0]  # the title, then the first frames
    for k, row in enumerate(layers):
        for i in row:
            w, h = size[i]
            x = centre[i] - left + margin
            if i in diagram.boxes:
                top = y + (rows[k] - h) / 2
                points[i] = (x, top, top + h)
                boxes[i] = (x - w / 2, top, w, h)
            else:  # a waypoint runs straight down through its layer
                points[i] = (x, y, y + rows[k])
        after = opens[k + 1] if k + 1 < depth else 0
        y += rows[k] + _GAP_Y + _BAND * (closes[k] + after)
    bottom = y - _GAP_Y
    # spread the arrows that leave or reach one box along its edge, ordered
    # by where their other end is, so they do not cross at the box
    start = _ports(chains, points, size, 0, 1)
    end = _ports(chains, points, size, -1, -2)
    edges = []
    for n, chain in enumerate(chains):
        line = [(start[n], points[chain[0]][2])]
        for way in chain[1:-1]:
            line.append((points[way][0], points[way][1]))
            line.append((points[way][0], points[way][2]))
        line.append((end[n], points[chain[-1]][1]))
        edges.append(line)
    frames = _frames(diagram, boxes)
    # nested frames grow outwards past the boxes; move the whole drawing
    # right so the outermost frame and its label keep the margin too
    shift = margin - min((x for x, _, _, _ in frames.values()), default=margin)
    if shift > 0:
        boxes = {k: (x + shift, y, w, h) for k, (x, y, w, h) in boxes.items()}
        frames = {k: (x + shift, y, w, h) for k, (x, y, w, h) in frames.items()}
        edges = [[(x + shift, y) for x, y in line] for line in edges]
    right = max(
        (x + w for x, _, w, _ in [*boxes.values(), *frames.values()]), default=0.0
    )
    # the title, drawn at x=16, needs room too
    right = max(right, 16.0 + width(diagram.title) * _CHAR)
    return Layout(boxes, edges, layers, frames, right + margin, bottom + margin)


def _ports(
    chains: list[list[str]],
    points: dict[str, tuple[float, float, float]],
    size: dict[str, tuple[float, float]],
    end: int,
    other: int,
) -> list[float]:
    """The x where each arrow meets its box at ``chain[end]``."""
    at: dict[str, list[int]] = {}
    for n, chain in enumerate(chains):
        at.setdefault(chain[end], []).append(n)
    xs = [0.0] * len(chains)
    for box, arrows in at.items():
        arrows.sort(key=lambda n: points[chains[n][other]][0])
        centre, count = points[box][0], len(arrows)
        step = min(16.0, size[box][0] * 0.6 / (count - 1)) if count > 1 else 0.0
        for j, n in enumerate(arrows):
            xs[n] = centre + (j - (count - 1) / 2) * step
    return xs


def _crossings(layers: list[list[str]], down: dict[str, list[str]]) -> int:
    """How many pairs of arrows cross between neighbouring layers."""
    return sum(_between(row, below, down) for row, below in itertools.pairwise(layers))


def _between(row: list[str], below: list[str], down: dict[str, list[str]]) -> int:
    """Crossings between one layer and the next."""
    where = {i: n for n, i in enumerate(below)}
    ends = [(a, where[b]) for a, i in enumerate(row) for b in down[i] if b in where]
    total = 0
    for n, (a1, b1) in enumerate(ends):
        for a2, b2 in ends[n + 1 :]:
            if (a1 - a2) * (b1 - b2) < 0:
                total += 1
    return total


_BUDGET = 20_000  # orderings tried by the exact search before it gives up


def _exact(
    layers: list[list[str]],
    down: dict[str, list[str]],
    cluster_of: dict[str, tuple[str, ...]],
    bound: int,
) -> list[list[str]] | None:
    """The ordering with fewest crossings, by search, for small diagrams.

    Returns ``None`` when the diagram is too big to search; the heuristic
    order stands then.
    """
    options: list[list[tuple[str, ...]]] = []
    total = 1
    for row in layers:
        perms = [p for p in _permutations(row, _BUDGET) if _contiguous(p, cluster_of)]
        total *= max(len(perms), 1)
        if total > _BUDGET:
            return None
        options.append(perms)
    best: list[list[str]] | None = None
    fewest = bound

    def search(k: int, chosen: list[list[str]], count: int) -> None:
        nonlocal best, fewest
        if count >= fewest:
            return
        if k == len(options):
            best, fewest = [list(row) for row in chosen], count
            return
        for perm in options[k]:
            row = list(perm)
            extra = _between(chosen[-1], row, down) if chosen else 0
            search(k + 1, [*chosen, row], count + extra)

    search(0, [], 0)
    return best


def _permutations(row: list[str], limit: int) -> list[tuple[str, ...]]:
    from itertools import islice, permutations

    return list(islice(permutations(row), limit + 1))


def _contiguous(order: tuple[str, ...], cluster_of: dict[str, Any]) -> bool:
    """Whether each cluster's boxes, nested ones included, sit together."""
    where: dict[str, list[int]] = {}
    for n, i in enumerate(order):
        for c in cluster_of.get(i) or ():
            where.setdefault(c, []).append(n)
    return all(spots[-1] - spots[0] + 1 == len(spots) for spots in where.values())


def _spans(diagram: Diagram, layer: dict[str, int]) -> dict[str, tuple[int, int]]:
    """The first and last layer of each cluster's boxes."""
    spans: dict[str, tuple[int, int]] = {}
    for cid in diagram.clusters:
        ks = [
            layer[b.id]
            for b in diagram.boxes.values()
            if _inside(diagram, b.cluster, cid)
        ]
        if ks:
            spans[cid] = (min(ks), max(ks))
    return spans


def _frames(
    diagram: Diagram, boxes: dict[str, tuple[float, float, float, float]]
) -> dict[str, tuple[float, float, float, float]]:
    """Each cluster's dashed frame: around its boxes and inner frames."""
    frames: dict[str, tuple[float, float, float, float]] = {}
    for cid in sorted(diagram.clusters, key=lambda c: -_depth(diagram, c)):
        parts = [boxes[b.id] for b in diagram.boxes.values() if b.cluster == cid]
        parts += [f for c, f in frames.items() if diagram.clusters[c].parent == cid]
        if not parts:
            continue
        x0 = min(x for x, _, _, _ in parts) - _FRAME
        y0 = min(y for _, y, _, _ in parts) - _BAND
        x1 = max(x + w for x, _, w, _ in parts) + _FRAME
        y1 = max(y + h for _, y, _, h in parts) + _FRAME
        # wide enough for its label, ``name · Type``
        cluster = diagram.clusters[cid]
        label = len(f"{cluster.name} · {cluster.type}") * _CHAR + 12
        x1 = max(x1, x0 + label)
        frames[cid] = (x0, y0, x1 - x0, y1 - y0)
    return frames


def _order(
    layers: list[list[str]],
    up: dict[str, list[str]],
    down: dict[str, list[str]],
    cluster_of: dict[str, tuple[str, ...]],
) -> list[list[str]]:
    """Order each layer to remove crossings: barycentre sweeps, then swaps."""
    best = [list(row) for row in layers]
    fewest = _crossings(layers, down)
    for _ in range(6):
        if not fewest:
            break
        for k in range(1, len(layers)):
            _sort(layers[k], layers[k - 1], up, cluster_of)
        for k in range(len(layers) - 2, -1, -1):
            _sort(layers[k], layers[k + 1], down, cluster_of)
        _transpose(layers, down, cluster_of)
        if (n := _crossings(layers, down)) < fewest:
            best, fewest = [list(row) for row in layers], n
    return best


def _transpose(
    layers: list[list[str]],
    down: dict[str, list[str]],
    cluster_of: dict[str, tuple[str, ...]],
) -> None:
    """Swap neighbours in a layer while that removes crossings."""
    better = True
    while better:
        better = False
        for row in layers:
            for n in range(len(row) - 1):
                a, b = row[n], row[n + 1]
                if cluster_of.get(a) != cluster_of.get(b):
                    continue  # a cluster's boxes stay together
                before = _crossings(layers, down)
                row[n], row[n + 1] = b, a
                if _crossings(layers, down) < before:
                    better = True
                else:
                    row[n], row[n + 1] = a, b


def _sort(
    row: list[str],
    other: list[str],
    links: dict[str, list[str]],
    cluster_of: dict[str, tuple[str, ...]],
) -> None:
    """Order ``row`` by its neighbours' mean position in ``other``."""
    where = {i: n for n, i in enumerate(other)}
    keys: dict[str, float] = {}
    for n, i in enumerate(row):
        near = [where[j] for j in links[i] if j in where]
        keys[i] = sum(near) / len(near) if near else float(n)
    # keep a cluster's boxes together, at their mean position
    groups: dict[Any, list[float]] = {}
    for i in row:
        groups.setdefault(cluster_of.get(i), []).append(keys[i])
    group_key = {g: sum(v) / len(v) for g, v in groups.items()}
    row.sort(key=lambda i: (group_key[cluster_of.get(i)], keys[i]))


def _gap(a: str, b: str, cluster_of: dict[str, tuple[str, ...]]) -> float:
    """Room between neighbours ``a`` and ``b``: more for each frame between them."""
    base = _GAP_X / 2 if a.startswith("~") and b.startswith("~") else _GAP_X
    between = set(cluster_of.get(a, ())) ^ set(cluster_of.get(b, ()))
    return base + _FRAME * len(between)


def _size(box: Box) -> tuple[float, float]:
    text = [f"{box.name}  {box.type}", *box.lines]
    w = max(width(t) for t in text) * _CHAR + 2 * _PAD
    h = (1 + len(box.lines)) * _LINE + 2 * _PAD - 4
    return max(w, 80.0), h


# --- SVG ----------------------------------------------------------------------

_STYLE = (
    ".pk-plot{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;fill:#1f2328}"
    ".pk-plot .box{fill:#f6f8fa;stroke:#57606a;stroke-width:1}"
    ".pk-plot .input,.pk-plot .output{fill:#ffffff}"
    ".pk-plot .changes{stroke:#9a6700;stroke-width:2}"
    ".pk-plot .cluster{fill:none;stroke:#8c959f;stroke-dasharray:5 4}"
    ".pk-plot .edge{fill:none;stroke:#57606a;stroke-width:1.2}"
    ".pk-plot .type,.pk-plot .sig,.pk-plot .label{fill:#57606a}"
    ".pk-plot .name,.pk-plot .title{font-weight:600}"
)


def _svg(diagram: Diagram, where: Layout) -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" class="pk-plot" '
        f'width="{where.width:.0f}" height="{where.height:.0f}" '
        f'viewBox="0 0 {where.width:.0f} {where.height:.0f}">',
        f"<style>{_STYLE}</style>",
        '<defs><marker id="pk-arrow" viewBox="0 0 10 10" refX="10" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0L10,5L0,10z" fill="#57606a"/></marker></defs>',
        f'<text class="title" x="16" y="26">{_esc(diagram.title)}</text>',
    ]
    for cid, (x0, y0, w, h) in where.frames.items():
        cluster = diagram.clusters[cid]
        out.append(
            f'<rect class="cluster" x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="6"/>'
            f'<text class="label" x="{x0 + 6:.1f}" y="{y0 + 14:.1f}">'
            f"{_esc(cluster.name)} · {_esc(cluster.type)}</text>"
        )
    for line in where.edges:
        d = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in line)
        out.append(f'<path class="edge" d="{d}" marker-end="url(#pk-arrow)"/>')
    for box in diagram.boxes.values():
        x, y, w, h = where.boxes[box.id]
        kind = "box" + ("" if box.kind == "step" else f" {box.kind}")
        if box.changes:
            kind += " changes"
        out.append(
            f'<g id="{box.id}"><rect class="{kind}" x="{x:.1f}" y="{y:.1f}" '
            f'width="{w:.1f}" height="{h:.1f}" rx="4"/>'
            f'<text x="{x + _PAD:.1f}" y="{y + _PAD + 10:.1f}">'
            f'<tspan class="name">{_esc(box.name)}</tspan>'
            f'<tspan class="type">  {_esc(box.type)}</tspan></text>'
        )
        for n, line in enumerate(box.lines, start=1):
            out.append(
                f'<text class="sig" x="{x + _PAD:.1f}" '
                f'y="{y + _PAD + 10 + n * _LINE:.1f}">{_esc(line)}</text>'
            )
        out.append("</g>")
    out.append("</svg>")
    return "\n".join(out)


def _chain(diagram: Diagram, cid: str | None) -> tuple[str, ...]:
    """The clusters around a box, innermost first."""
    chain: list[str] = []
    while cid is not None:
        chain.append(cid)
        cid = diagram.clusters[cid].parent
    return tuple(chain)


def _depth(diagram: Diagram, cid: str | None) -> int:
    n = 0
    while cid is not None:
        cid = diagram.clusters[cid].parent
        n += 1
    return n


def _inside(diagram: Diagram, cid: str | None, outer: str) -> bool:
    while cid is not None:
        if cid == outer:
            return True
        cid = diagram.clusters[cid].parent
    return False


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# --- Mermaid and DOT ------------------------------------------------------------


def _mermaid(diagram: Diagram) -> str:
    out = ["flowchart TB"]

    def box(b: Box, indent: str) -> str:
        text = "<br/>".join(
            [f"<b>{_mm(b.name)}</b> {_mm(b.type)}", *(_mm(line) for line in b.lines)]
        )
        shape = ('(["', '"])') if b.kind != "step" else ('["', '"]')
        return f"{indent}{b.id}{shape[0]}{text}{shape[1]}"

    def emit(cid: str | None, indent: str) -> None:
        for b in diagram.boxes.values():
            if b.cluster == cid:
                out.append(box(b, indent))
        for c in diagram.clusters.values():
            if c.parent == cid and any(
                _inside(diagram, b.cluster, c.id) for b in diagram.boxes.values()
            ):
                out.append(f'{indent}subgraph {c.id}["{_mm(c.name)} · {_mm(c.type)}"]')
                emit(c.id, indent + "  ")
                out.append(f"{indent}end")

    emit(None, "  ")
    out.extend(f"  {source} --> {target}" for source, target in diagram.edges)
    changed = [b.id for b in diagram.boxes.values() if b.changes]
    if changed:
        out.append("  classDef changes stroke:#9a6700,stroke-width:2px")
        out.append(f"  class {','.join(changed)} changes")
    return "\n".join(out) + "\n"


def _mm(text: str) -> str:
    """Escape text for a quoted Mermaid label."""
    return (
        text.replace("&", "#amp;")
        .replace('"', "#quot;")
        .replace("<", "#lt;")
        .replace(">", "#gt;")
    )


def _dot(diagram: Diagram) -> str:
    out = [
        f"digraph {json.dumps(diagram.title)} {{",
        "  rankdir=TB;",
        '  node [shape=box, style="rounded,filled", fillcolor="#f6f8fa", '
        'fontname="monospace", fontsize=10];',
    ]

    def emit(cid: str | None, indent: str) -> None:
        for b in diagram.boxes.values():
            if b.cluster == cid:
                label = "\\n".join([f"{b.name}  {b.type}", *b.lines])
                extra = ', color="#9a6700", penwidth=2' if b.changes else ""
                if b.kind != "step":
                    extra += ', fillcolor="#ffffff"'
                out.append(f"{indent}{b.id} [label={_dq(label)}{extra}];")
        for c in diagram.clusters.values():
            if c.parent == cid:
                out.append(f"{indent}subgraph cluster_{c.id} {{")
                out.append(
                    f"{indent}  style=dashed; label={_dq(f'{c.name} · {c.type}')};"
                )
                emit(c.id, indent + "  ")
                out.append(f"{indent}}}")

    emit(None, "  ")
    out.extend(f"  {source} -> {target};" for source, target in diagram.edges)
    out.append("}")
    return "\n".join(out) + "\n"


def _dq(text: str) -> str:
    """A DOT double-quoted string; ``\\n`` line breaks are kept."""
    return (
        '"'
        + text.replace("\\", "\\\\").replace('"', '\\"').replace("\\\\n", "\\n")
        + '"'
    )
