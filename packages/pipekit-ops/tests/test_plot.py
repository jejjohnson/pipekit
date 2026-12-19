"""`plot`: SVG, Mermaid and DOT diagrams from the inspection record (#461)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from itertools import combinations, pairwise

import pipekit_ops as pk
import pytest
from pipekit_ops.display._plot import _diagram, layout
from pipekit_ops.display._record import inspect

from ._emit_mock import SCENE, plume_graph, retrieval


Point = tuple[float, float]


def _cross(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Whether segments p and q cross at a point inside both."""

    def side(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = side(q1, q2, p1), side(q1, q2, p2)
    d3, d4 = side(p1, p2, q1), side(p1, p2, q2)
    return d1 * d2 < 0 and d3 * d4 < 0


def _crossings(lines: list[list[Point]]) -> int:
    count = 0
    for a, b in combinations(lines, 2):
        segments_a = list(pairwise(a))
        segments_b = list(pairwise(b))
        count += sum(_cross(*s, *t) for s in segments_a for t in segments_b)
    return count


@pytest.mark.parametrize("expand", [False, True])
def test_plume_graph_lays_out_with_no_crossing_edges(expand: bool) -> None:
    diagram = _diagram(inspect(plume_graph(), {"scene": SCENE}), expand)
    where = layout(diagram)
    assert _crossings(where.edges) == 0
    # the wiring is the graph's, fan-in included
    targets = [t for _, t in diagram.edges]
    assert targets.count("n_quantify") == 3
    assert targets.count("n_wind_at") == 2


def test_boxes_do_not_overlap() -> None:
    where = layout(_diagram(inspect(plume_graph(), {"scene": SCENE}), True))
    for (x1, y1, w1, h1), (x2, y2, w2, h2) in combinations(where.boxes.values(), 2):
        assert x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1


def test_arrows_avoid_boxes_they_do_not_join() -> None:
    diagram = _diagram(inspect(plume_graph(), {"scene": SCENE}), False)
    where = layout(diagram)
    for (source, target), line in zip(diagram.edges, where.edges, strict=True):
        for box, (x, y, w, h) in where.boxes.items():
            if box in (source, target):
                continue
            for (ax, ay), (bx, by) in pairwise(line):
                # sample each segment; none may pass through another box
                for t in (i / 20 for i in range(21)):
                    px, py = ax + t * (bx - ax), ay + t * (by - ay)
                    assert not (x < px < x + w and y < py < y + h), (
                        source,
                        target,
                        box,
                    )


def test_svg_is_well_formed_and_marks_changing_steps() -> None:
    svg = pk.plot(retrieval(), SCENE)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert 'class="box changes"' in svg  # bad_bands changes the band count
    assert "GeoSwath (band=285, row=1280, col=1242) f32 · swath · L" in svg


def test_expand_nested_draws_dashed_clusters() -> None:
    collapsed = pk.plot(plume_graph(), {"scene": SCENE})
    expanded = pk.plot(plume_graph(), {"scene": SCENE}, expand_nested=True)
    assert 'class="cluster"' not in collapsed
    assert expanded.count('class="cluster"') == 2  # the retrieval and preprocess
    assert "Sequential · 6 ops" in collapsed


# Mermaid's flowchart grammar, for the lines `plot` writes
_ID = r"[A-Za-z_][A-Za-z0-9_]*"
_LABEL = r'"[^"]*"'
_LINE = re.compile(
    "|".join(
        [
            rf"{_ID}\[{_LABEL}\]",
            rf"{_ID}\(\[{_LABEL}\]\)",
            rf"subgraph {_ID}\[{_LABEL}\]",
            r"end",
            rf"{_ID} --> {_ID}",
            rf"classDef {_ID} [\w:#,\-]+",
            rf"class {_ID}(,{_ID})* {_ID}",
        ]
    )
)


def _check_mermaid(text: str) -> None:
    lines = text.splitlines()
    assert lines[0] == "flowchart TB"
    depth = 0
    defined: set[str] = set()
    for line in lines[1:]:
        body = line.strip()
        assert _LINE.fullmatch(body), body
        if body.startswith("subgraph"):
            depth += 1
        elif body == "end":
            depth -= 1
            assert depth >= 0
        elif "-->" in body:
            a, b = body.split(" --> ")
            assert a in defined and b in defined, body
        elif not body.startswith("class"):
            defined.add(re.match(_ID, body).group(0))  # type: ignore[union-attr]
    assert depth == 0


@pytest.mark.parametrize("expand", [False, True])
def test_mermaid_output_parses(expand: bool) -> None:
    _check_mermaid(
        pk.plot(plume_graph(), {"scene": SCENE}, to="mermaid", expand_nested=expand)
    )
    _check_mermaid(pk.plot(retrieval(), SCENE, to="mermaid", expand_nested=expand))


def test_mermaid_escapes_labels() -> None:
    text = pk.plot(pk.Identity(name='a"<b>'), to="mermaid")
    _check_mermaid(text)
    assert "#quot;" in text and "#lt;" in text


def test_dot_output() -> None:
    dot = pk.plot(plume_graph(), {"scene": SCENE}, to="dot", expand_nested=True)
    assert dot.startswith('digraph "plume (Graph)" {')
    assert dot.count("{") == dot.count("}")
    assert "subgraph cluster_c_emit_ch4_retrieval {" in dot
    assert "n_wind -> n_wind_at;" in dot


def test_unknown_format() -> None:
    with pytest.raises(ValueError, match="to must be one of"):
        pk.plot(pk.Identity(), to="png")


def test_a_graph_inside_a_sequential_opens_into_a_cluster() -> None:
    a = pk.Input("a")
    inner = pk.Graph(inputs={"a": a}, outputs={"out": pk.Identity()(a)}, name="inner")
    pipe = pk.Sequential(
        {"first": pk.Identity(), "inner": inner, "last": pk.Identity()}
    )
    diagram = _diagram(inspect(pipe), True)
    assert ("n_first", "n_inner_identity") in diagram.edges
    assert ("n_inner_identity", "n_last") in diagram.edges
    assert _crossings(layout(diagram).edges) == 0
    _check_mermaid(pk.plot(pipe, to="mermaid", expand_nested=True))


def test_names_that_differ_only_in_punctuation_get_their_own_boxes() -> None:
    pipe = pk.Sequential({"a-b": pk.Identity(), "a_b": pk.Identity()})
    diagram = _diagram(inspect(pipe), False)
    assert len(diagram.boxes) == 2
    ((source, target),) = diagram.edges
    assert source != target
    pk.plot(pipe)  # lays out
    _check_mermaid(pk.plot(pipe, to="mermaid"))


def test_a_fanout_draws_its_branches_side_by_side() -> None:
    fan = pk.Fanout({"left": pk.Identity(), "right": pk.Identity()})
    assert _diagram(inspect(fan), False).edges == []
    pipe = pk.Sequential({"first": pk.Identity(), "fan": fan})
    diagram = _diagram(inspect(pipe), True)
    assert set(diagram.edges) == {("n_first", "n_fan_left"), ("n_first", "n_fan_right")}


def test_deeply_nested_frames_stay_inside_the_svg() -> None:
    op: pk.Operator = pk.Identity()
    for _ in range(4):
        op = pk.Sequential([op])
    svg = pk.plot(op, expand_nested=True)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    _, _, width, _ = (float(v) for v in root.get("viewBox", "").split())
    rects = [r for r in root.iter(f"{ns}rect")]
    texts = [t for t in root.iter(f"{ns}text")]
    for el in rects + texts:
        x = float(el.get("x", "0"))
        assert x >= 0
        assert x + float(el.get("width", "0")) <= width


def test_a_long_cluster_label_fits_its_frame_and_the_svg() -> None:
    name = "a_very_long_descriptive_preprocessing_stage_name"
    op = pk.Sequential({name: pk.Sequential({"a": pk.Identity()})})
    root = ET.fromstring(pk.plot(op, expand_nested=True))
    ns = "{http://www.w3.org/2000/svg}"
    _, _, width, _ = (float(v) for v in root.get("viewBox", "").split())
    frame = next(r for r in root.iter(f"{ns}rect") if r.get("class") == "cluster")
    label = f"{name} · Sequential"
    needed = len(label) * 7.0
    right = float(frame.get("x", "0")) + float(frame.get("width", "0"))
    assert float(frame.get("width", "0")) >= needed
    assert right <= width


def test_an_output_that_reads_an_input_keeps_its_signature() -> None:
    x = pk.Input("x")
    graph = pk.Graph(inputs={"x": x}, outputs={"out": x})
    diagram = _diagram(inspect(graph, SCENE), expand=False)
    (out,) = [b for b in diagram.boxes.values() if b.kind == "output"]
    assert "?" not in out.lines[0]


def test_a_nested_graph_keeps_which_input_each_arrow_feeds() -> None:
    a, b = pk.Input("a"), pk.Input("b")
    inner = pk.Graph(
        inputs={"a": a, "b": b},
        outputs={"l": pk.Identity(name="left")(a), "r": pk.Identity(name="right")(b)},
    )
    x, y = pk.Input("x"), pk.Input("y")
    outer = pk.Graph(inputs={"x": x, "y": y}, outputs={"out": inner(x, y)})
    diagram = _diagram(inspect(outer), expand=True)
    names = {bid: box.name for bid, box in diagram.boxes.items()}
    edges = {
        (names[s], names[t]) for s, t in diagram.edges if names[t] in ("left", "right")
    }
    assert edges == {("x", "left"), ("y", "right")}


def test_sibling_clusters_do_not_overlap() -> None:
    def wrapped() -> pk.Operator:
        return pk.Sequential([pk.Sequential([pk.Identity()])])

    op = pk.Fanout({"a": wrapped(), "b": wrapped()})
    where = layout(_diagram(inspect(op), expand=True))
    frames = list(where.frames.values())
    for (x0, _, w0, _), (x1, _, w1, _) in combinations(frames, 2):
        nested = (x0 <= x1 and x1 + w1 <= x0 + w0) or (x1 <= x0 and x0 + w0 <= x1 + w1)
        assert nested or x0 + w0 <= x1 or x1 + w1 <= x0


def test_a_graph_subclass_is_drawn_as_a_graph() -> None:
    class MyGraph(pk.Graph):
        pass

    x = pk.Input("x")
    graph = MyGraph(inputs={"x": x}, outputs={"out": pk.Identity()(x)})
    diagram = _diagram(inspect(graph, SCENE), expand=False)
    assert any(b.kind == "output" for b in diagram.boxes.values())


def test_a_sequential_subclass_is_drawn_as_a_chain() -> None:
    class Pipeline(pk.Sequential):
        pass

    diagram = _diagram(
        inspect(Pipeline({"a": pk.Identity(), "b": pk.Identity()})), expand=False
    )
    names = {bid: box.name for bid, box in diagram.boxes.items()}
    assert {(names[s], names[t]) for s, t in diagram.edges} == {("a", "b")}


def test_a_long_title_fits_the_svg() -> None:
    name = (
        "a_very_long_name_for_a_pipeline_that_describes_its_whole_processing_workflow"
    )
    op = pk.Sequential({"a": pk.Identity()}, name=name)
    root = ET.fromstring(pk.plot(op))
    _, _, width, _ = (float(v) for v in root.get("viewBox", "").split())
    assert width >= 16 + len(f"{name} (Sequential)") * 7.0
