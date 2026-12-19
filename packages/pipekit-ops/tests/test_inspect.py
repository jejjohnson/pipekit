"""inspect(op, signature): a JSON-able record of an operator tree (#457)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from pipekit_ops import (
    AssertSignature,
    Cache,
    Fanout,
    FittedAttr,
    Graph,
    Identity,
    Input,
    Operator,
    OpInfo,
    QCError,
    Sequential,
    Signature,
    inspect,
)


class Rescale(Operator):
    """Scale and offset radiances.

    Args:
        scale: The factor. Applied first.
        offset: Added after scaling,
            in the output's units.
    """

    __doc_url__ = "https://example.org/rescale"
    backends = ("numpy", "jax")

    def __init__(self, *, scale: float = 1.0, offset: float = 0.0) -> None:
        self.scale = scale
        self.offset = offset

    def _apply(self, x: object) -> object:
        return x


class BadBandMask(Operator):
    def __init__(self, *, keep: int, windows: tuple = ((1340, 1450),)) -> None:
        self.keep = keep
        self.windows = windows

    def _apply(self, x: object) -> object:
        return x

    def compute_output_signature(self, sig: Signature | None) -> Signature | None:
        return None if sig is None else sig.replace_dims({"band": self.keep})


class MatchedFilter(Operator):
    def __init__(self, *, target: str = "ch4") -> None:
        self.target = target

    def fit(self, x: np.ndarray) -> MatchedFilter:
        self.mean_ = np.zeros(x.shape[0])
        return self

    def _apply(self, x: object) -> object:
        return x

    def compute_output_signature(self, sig: Signature | None) -> Signature | None:
        if sig is None:
            return None
        return Signature(dims=(("band", 1), *sig.dims[1:]), dtype=sig.dtype)


class Add(Operator):
    def _apply(self, a: object, b: object) -> object:
        return a


SCENE = Signature(
    dims=(("band", 285), ("y", 8), ("x", 9)),
    dtype="float32",
    carrier="GeoArray",
    extras={"crs": "EPSG:32611"},
    labels={"band": tuple(range(285))},
)


def retrieval() -> Sequential:
    return Sequential(
        {
            "preprocess": Sequential(
                {"rescale": Rescale(scale=1e-4), "bad_bands": BadBandMask(keep=246)}
            ),
            "matched_filter": MatchedFilter(),
        }
    )


def test_the_record_follows_names_paths_and_signatures() -> None:
    info = inspect(retrieval(), SCENE)
    assert [i.path for i in info.walk()] == [
        "",
        "preprocess",
        "preprocess.rescale",
        "preprocess.bad_bands",
        "matched_filter",
    ]
    pre = info.children[0]
    assert pre.in_sig == SCENE
    assert pre.out_sig.dims[0] == ("band", 246)
    assert info.out_sig.dims[0] == ("band", 1)
    # carrier and grid carried through steps that predate the display fields
    assert info.out_sig.carrier == "GeoArray"
    assert info.out_sig.extras == {"crs": "EPSG:32611"}
    # labels no longer fit once the band count changed
    assert pre.children[0].out_sig.labels["band"] == tuple(range(285))
    assert "band" not in pre.out_sig.labels


def test_signatures_match_the_summaries_of_today() -> None:
    pipe = retrieval()
    assert inspect(pipe, SCENE).out_sig == pipe.compute_output_signature(SCENE)
    a, b = Input("a"), Input("b")
    graph = Graph(
        inputs={"a": a, "b": b},
        outputs={"sum": Add()(MatchedFilter()(a), b), "raw": a},
    )
    sigs = {"a": SCENE, "b": Signature(dims=(("band", 1), ("y", 8), ("x", 9)))}
    info = inspect(graph, sigs)
    expected = graph.output_signatures(sigs)
    by_name = {child.name: child for child in info.children}
    for output, source in info.outputs.items():
        assert by_name[source].out_sig == expected[output]
    assert [c.type for c in info.children] == ["Input", "Input", "MatchedFilter", "Add"]
    assert by_name["add"].parents == ["matched_filter", "b"]
    assert info.outputs == {"sum": "add", "raw": "a"}


def test_changed_is_true_exactly_where_a_value_differs_from_its_default() -> None:
    params = {p.name: p for p in inspect(Rescale(scale=2.0)).params}
    assert params["scale"].changed is True
    assert params["offset"].changed is False
    assert params["offset"].default == 0.0
    mask = {p.name: p for p in inspect(BadBandMask(keep=3)).params}
    assert mask["keep"].changed is True and mask["keep"].required is True
    # a tuple default and the list a config may hold agree
    assert mask["windows"].changed is False


def test_descriptions_come_from_the_args_section() -> None:
    params = {p.name: p for p in inspect(Rescale()).params}
    assert params["scale"].description == "The factor."
    assert params["offset"].description == "Added after scaling, in the output's units."


def test_the_record_carries_fitted_state_backends_hash_and_docs() -> None:
    mf = MatchedFilter().fit(np.ones((4, 2)))
    info = inspect(Sequential([Rescale(), mf]))
    rescale, matched = info.children
    assert rescale.backends == ("numpy", "jax")
    assert rescale.doc_url == "https://example.org/rescale"
    assert matched.fitted == {"mean_": FittedAttr((4,), "float64", 32)}
    assert matched.is_fitted is True
    assert info.is_fitted is True
    assert len(info.hash or "") == 64


def test_nested_operators_are_children_not_params() -> None:
    info = inspect(Cache(Rescale(scale=3.0)), SCENE)
    assert [p.name for p in info.params if p.name == "op"] == []
    assert [c.type for c in info.children] == ["Rescale"]
    assert info.children[0].in_sig == SCENE


class _EachItem(Operator):
    """A wrapper that hands its child something other than its input."""

    def __init__(self, inner: Operator) -> None:
        self.inner = inner

    def _apply(self, x: Any) -> Any:
        return [self.inner(item) for item in x]


def test_a_wrapper_that_does_not_say_it_passes_its_input_gives_an_unknown() -> None:
    info = inspect(_EachItem(Rescale(scale=3.0)), SCENE)
    assert info.children[0].in_sig is None


def test_a_nested_sequential_inside_a_graph_round_trips_through_json() -> None:
    a = Input("scene")
    graph = Graph(inputs={"scene": a}, outputs={"out": retrieval()(a)})
    info = inspect(graph, SCENE)
    text = json.dumps(info.to_dict())
    back = OpInfo.from_dict(json.loads(text))
    assert back.to_dict() == info.to_dict()
    assert [i.out_sig for i in back.walk()] == [i.out_sig for i in info.walk()]
    assert back.walk()[-1].out_sig.extras == {"crs": "EPSG:32611"}
    assert back.children[1].children[0].children[1].path == (
        "sequential.preprocess.bad_bands"
    )


def test_unknown_signatures_stay_unknown() -> None:
    info = inspect(retrieval())
    assert all(i.in_sig is None and i.out_sig is None for i in info.walk())


def test_a_node_never_takes_an_input_name() -> None:
    x = Input("identity")
    graph = Graph(inputs={"identity": x}, outputs={"raw": x, "out": Identity()(x)})
    info = inspect(graph)
    assert info.outputs == {"raw": "identity", "out": "identity_1"}
    node = next(c for c in info.children if c.type == "Identity")
    assert node.parents == ["identity"]


def test_an_assert_signature_that_does_not_fit_raises() -> None:
    with pytest.raises(QCError):
        inspect(AssertSignature("y"), Signature(dims=(("x", 4),)))


def test_carried_display_fields_reach_later_graph_nodes() -> None:
    sig = Signature(dims=(("x", 4),), carrier="GeoArray", extras={"crs": "EPSG:4326"})
    x = Input("x")
    graph = Graph(inputs={"x": x}, outputs={"y": Identity()(Identity()(x))})
    info = inspect(graph, {"x": sig})
    last = info.children[-1]
    assert last.in_sig.carrier == "GeoArray"
    assert last.out_sig.extras == {"crs": "EPSG:4326"}
    assert info.out_sig.carrier == "GeoArray"


def _two_input_graph() -> Graph:
    a, b = Input("a"), Input("b")
    return Graph(inputs={"a": a, "b": b}, outputs={"y": Identity()(a)})


def test_a_nested_multi_input_graph_gets_its_parents_by_input_name() -> None:
    sig = Signature(dims=(("x", 4),))
    a, b = Input("a"), Input("b")
    inner = _two_input_graph()
    outer = Graph(inputs={"a": a, "b": b}, outputs={"y": inner(a, b)})
    info = inspect(outer, {"a": sig, "b": sig})
    node = info.children[-1]
    assert node.type == "Graph"
    assert node.children[0].out_sig == sig  # inner input "a"


def test_a_graph_inside_a_sequential_hands_on_a_dict() -> None:
    sig = Signature(dims=(("x", 4),))
    x = Input("x")
    graph = Graph(inputs={"x": x}, outputs={"y": Identity()(x)})
    info = inspect(Sequential([graph, Identity()]), sig)
    assert info.children[1].in_sig is None
    assert info.out_sig is None


def test_a_wrapped_child_that_rejects_its_input_raises() -> None:
    sig = Signature(dims=(("x", 4),))
    with pytest.raises(QCError):
        inspect(Fanout({"bad": AssertSignature("y")}), sig)


class _Source(Operator):
    """A node with no parents that knows its own output."""

    def _apply(self, x: Any) -> Any:
        return x

    def compute_output_signature(self, input_signature: Any) -> Any:
        return Signature(dims=(("x", 3),))


def test_a_source_node_keeps_its_own_signature() -> None:
    from pipekit_ops.core._graph import Node

    a = Input("a")
    src = Node(_Source(), ())
    graph = Graph(inputs={"a": a}, outputs={"src": src, "a": a})
    info = inspect(graph, SCENE)
    (node,) = [c for c in info.children if c.type == "_Source"]
    assert node.out_sig == Signature(dims=(("x", 3),))


def test_a_nested_graph_keeps_the_inputs_that_are_known() -> None:
    a, b = Input("a"), Input("b")
    inner = Graph(inputs={"a": a, "b": b}, outputs={"out": Identity()(a)})
    x, y = Input("x"), Input("y")
    outer = Graph(inputs={"x": x, "y": y}, outputs={"out": inner(x, y)})
    info = inspect(outer, {"x": SCENE})
    (nested,) = [c for c in info.children if c.type == "Graph"]
    (step,) = [c for c in nested.children if c.type == "Identity"]
    assert step.in_sig == SCENE


def test_a_subclass_keeps_its_container_kind() -> None:
    class Pipeline(Sequential):
        pass

    class MyGraph(Graph):
        pass

    x = Input("x")
    assert inspect(Pipeline([Identity()])).kind == "sequential"
    assert (
        inspect(MyGraph(inputs={"x": x}, outputs={"o": Identity()(x)})).kind == "graph"
    )
    assert inspect(Identity()).kind is None
    back = OpInfo.from_dict(
        json.loads(json.dumps(inspect(Pipeline([Identity()])).to_dict()))
    )
    assert back.kind == "sequential"
