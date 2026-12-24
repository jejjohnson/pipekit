"""Operators take an optional ``name=``, and containers name their children (#454)."""

from __future__ import annotations

import pickle

import pytest
from pipekit_ops import (
    Graph,
    Identity,
    Input,
    Operator,
    Sequential,
    Tap,
    Try,
    dumps,
    loads,
    pipeline_hash,
)
from pipekit_ops.core._operator import snake_case


class Rescale(Operator):
    def __init__(self, *, scale: float = 1.0) -> None:
        self.scale = scale

    def _apply(self, x: float) -> float:
        return x * self.scale


class MatchedFilter(Operator):
    def __init__(self, *, target: str = "ch4") -> None:
        self.target = target

    def _apply(self, x: float) -> float:
        return x


class Add(Operator):
    def _apply(self, a: float, b: float) -> float:
        return a + b


def test_an_explicit_name_wins_over_the_key_and_the_class() -> None:
    pipe = Sequential({"first": Rescale(name="rescale_in"), "second": Rescale()})
    pipe = pipe | MatchedFilter()
    assert list(pipe.named_children()) == ["rescale_in", "second", "matched_filter"]


def test_without_a_name_or_key_an_operator_is_named_after_its_class() -> None:
    assert MatchedFilter().name == "matched_filter"
    assert MatchedFilter(name="mf").name == "mf"
    assert Identity(name="skip").name == "skip"


def test_an_operator_without_a_constructor_refuses_other_arguments() -> None:
    with pytest.raises(TypeError, match=r"Add\(\) takes no arguments"):
        Add(scale=2.0)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError, match=r"Add\(\) takes no arguments"):
        Add(2.0)  # ty: ignore[too-many-positional-arguments]


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        ("MatchedFilter", "matched_filter"),
        ("NDVI", "ndvi"),
        ("HTTPGet", "http_get"),
    ],
)
def test_snake_case(cls: str, expected: str) -> None:
    assert snake_case(cls) == expected


def test_names_nobody_gave_are_made_unique_with_a_suffix() -> None:
    pipe = Sequential([Rescale(), Rescale(), Rescale(name="rescale_1")])
    assert list(pipe.named_children()) == ["rescale", "rescale_2", "rescale_1"]


def test_the_same_operator_at_two_steps_is_named_at_each() -> None:
    step = Rescale(name="half")
    pipe = Sequential([step, step])
    assert list(pipe.named_children()) == ["half", "half_1"]


def test_two_siblings_with_one_name_raise() -> None:
    with pytest.raises(ValueError, match="named 'a'"):
        Sequential([Rescale(name="a"), MatchedFilter(name="a")])
    with pytest.raises(ValueError, match="named 'a'"):
        Sequential({"a": Rescale(), "b": MatchedFilter(name="a")})
    x = Input("x")
    with pytest.raises(ValueError, match="named 'a'"):
        Graph(inputs={"x": x}, outputs={"y": Rescale(name="a")(Rescale(name="a")(x))})


def test_a_name_must_be_a_non_empty_string() -> None:
    with pytest.raises(TypeError, match="non-empty string"):
        Rescale(name="")
    with pytest.raises(TypeError, match="non-empty string"):
        Sequential({"": Rescale()})


def test_the_name_is_not_config_and_does_not_change_the_hash() -> None:
    assert Rescale(scale=2.0, name="a").get_config() == {"scale": 2.0}
    assert Identity(name="a").get_config() == {}
    named = Sequential({"pre": Rescale(name="a"), "mf": MatchedFilter()})
    plain = Sequential([Rescale(), MatchedFilter()])
    assert pipeline_hash(named) == pipeline_hash(plain)
    assert dumps(named) == dumps(plain)
    renamed = Sequential([Rescale(name="b"), MatchedFilter(name="c")])
    assert pipeline_hash(renamed) == pipeline_hash(plain)


def test_a_name_survives_pickling_and_is_dropped_by_a_saved_state() -> None:
    op = Rescale(scale=2.0, name="half")
    assert pickle.loads(pickle.dumps(op)).name == "half"
    assert loads(dumps(op)).name == "rescale"


def test_look_a_step_up_by_name_and_nest_the_lookups() -> None:
    regrid = Rescale(scale=60.0)
    pipe = Sequential(
        {
            "preprocess": Sequential({"rescale": Rescale(), "regrid": regrid}),
            "matched_filter": MatchedFilter(),
        }
    )
    assert pipe["preprocess"]["regrid"] is regrid
    assert pipe["matched_filter"].name == "matched_filter"
    assert pipe[0]["regrid"] is regrid
    with pytest.raises(KeyError, match="no step named 'nope'"):
        pipe["nope"]


def test_pipe_keeps_the_names_of_its_operands() -> None:
    head = Sequential({"pre": Rescale()})
    tail = Sequential({"mf": MatchedFilter(), "post": Rescale()})
    joined = head | tail
    assert list(joined.named_children()) == ["pre", "mf", "post"]
    assert list((Rescale(name="a") | tail).named_children()) == ["a", "mf", "post"]
    assert list(joined[1:].named_children()) == ["mf", "post"]


def test_containers_name_children_by_the_attribute_they_hold_them_under() -> None:
    guarded = Try(Rescale(), MatchedFilter(name="fallback_mf"), on=(KeyError,))
    names = list(guarded.named_children())
    assert names[1] == "fallback_mf"
    assert len(names) == 2


def test_graph_names_its_nodes_and_looks_them_up() -> None:
    a, b = Input("a"), Input("b")
    total = Add(name="total")(Rescale()(a), b)
    graph = Graph(inputs={"a": a, "b": b}, outputs={"total": total})
    assert list(graph.named_children()) == ["rescale", "total"]
    assert isinstance(graph["total"], Add)
    with pytest.raises(KeyError, match="no operator named"):
        graph["nope"]


def test_an_operator_with_its_own_name_setting_keeps_it() -> None:
    tap = Tap(print, name="peek")
    assert tap.name == "peek"
    assert tap.get_config()["name"] == "peek"
    # its own name is a setting, not a display name: siblings get suffixes
    pipe = Sequential([Tap(print, name="peek"), Tap(print, name="peek")])
    assert list(pipe.named_children()) == ["peek", "peek_1"]


def test_an_operator_taking_keywords_keeps_name_as_one_of_them() -> None:
    class Rename(Operator):
        def __init__(self, **names: str) -> None:
            self.names = names

        def _apply(self, x: object) -> object:
            return x

    op = Rename(name="label", y="lat")
    assert op.names == {"name": "label", "y": "lat"}
    assert op.name == "rename"


def test_one_operator_held_under_two_keys_is_named_by_each_key() -> None:
    from pipekit_ops import Fanout

    shared = Identity()
    fan = Fanout({"first": shared, "second": shared})
    assert list(fan.named_children()) == ["first", "second"]


def test_renaming_an_operator_renames_it_for_lookups() -> None:
    step = Identity(name="old")
    pipe = Sequential([step, Rescale()])
    step.name = "new"
    assert pipe["new"] is step
    with pytest.raises(KeyError):
        pipe["old"]


def test_a_sequential_rebuilt_without_its_constructor_has_no_keys() -> None:
    pipe = Sequential({"a": Rescale(), "b": Rescale()})
    bare = object.__new__(Sequential)
    bare.operators = list(pipe.operators)  # as a pytree or an old pickle leaves it
    assert bare.step_keys() == [None, None]
    assert list(bare.named_children()) == ["rescale", "rescale_1"]
    assert len(bare[1:]) == 1


def test_an_operator_pickled_before_names_keeps_its_own_name_setting() -> None:
    from pipekit_ops import AssertHasAttribute

    op = AssertHasAttribute("real")
    # what an instance pickled before ``name`` was a property holds
    old = object.__new__(AssertHasAttribute)
    old.__dict__.update(
        {k: v for k, v in op.__dict__.items() if k != "_display_name"}, name="real"
    )
    back = pickle.loads(pickle.dumps(old))
    assert back.name == "real"
    assert back.get_config() == op.get_config()
    back(1.0 + 2.0j)  # has .real: passes


def test_a_generic_container_suffixes_two_children_given_one_name() -> None:
    guarded = Try(Rescale(name="a"), MatchedFilter(name="a"), on=(KeyError,))
    assert list(guarded.named_children()) == ["a", "a_1"]
