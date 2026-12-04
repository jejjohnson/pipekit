"""Phase P9: `Operator.open`, `Operator.close`, `Operator.children` and `opened`."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pipekit_ops import (
    Branch,
    Cache,
    Coalesce,
    EveryN,
    Graph,
    Identity,
    Input,
    Operator,
    Retry,
    Sequential,
    Stop,
    Switch,
    When,
    opened,
    pipeline_hash,
)

from tests.test_gate_a1_round_trip import CASES, SKIP


class Rec(Operator):
    """Records its opens and closes in a shared log."""

    def __init__(self, name: str, log: list[str] | None = None) -> None:
        self.name = name
        self._log = [] if log is None else log

    def open(self) -> None:
        self._log.append(f"open {self.name}")

    def close(self, ok: bool) -> None:
        self._log.append(f"close {self.name} {ok}")

    def _apply(self, x: Any) -> Any:
        return x


class FailsToOpen(Rec):
    def open(self) -> None:
        raise OSError(f"cannot open {self.name}")


class FailsToClose(Rec):
    def close(self, ok: bool) -> None:
        super().close(ok)
        raise OSError(f"cannot close {self.name}")


def test_g9_1_opens_in_run_order_and_closes_in_reverse():
    log: list[str] = []
    pipe = Sequential([Rec("a", log), Rec("b", log), Rec("c", log)])
    with opened(pipe) as same:
        assert same is pipe
        assert pipe(1) == 1
    assert log == [
        "open a",
        "open b",
        "open c",
        "close c True",
        "close b True",
        "close a True",
    ]


def test_g9_2_a_failed_open_closes_those_opened_and_propagates():
    log: list[str] = []
    pipe = Sequential([Rec("a", log), FailsToOpen("b", log), Rec("c", log)])
    with pytest.raises(OSError, match="cannot open b"), opened(pipe):
        pytest.fail("the block must not run")
    assert log == ["open a", "close a False"]


def test_g9_3_an_error_in_the_block_closes_with_ok_false():
    log: list[str] = []
    pipe = Sequential([Rec("a", log), Rec("b", log)])
    with pytest.raises(ValueError, match="boom"), opened(pipe):
        raise ValueError("boom")
    assert log == ["open a", "open b", "close b False", "close a False"]


@pytest.mark.parametrize(
    ("flags", "ok"),
    [
        ({}, False),
        ({"resumable": True}, True),
        ({"complete": True}, True),
    ],
)
def test_a_stop_leaving_the_block_is_ok_when_resumable_or_complete(flags, ok):
    log: list[str] = []
    with pytest.raises(Stop), opened(Rec("a", log)):
        raise Stop("budget", **flags)
    assert log == ["open a", f"close a {ok}"]


def test_g9_4_an_operator_nested_twice_deep_opens_and_closes_once():
    log: list[str] = []
    inner = Rec("x", log)
    pipe = When(
        EveryN(2),
        Retry(Sequential([inner]), attempts=2, base_delay=0, on=(OSError,)),
    )
    with opened(pipe):
        pipe(1)
        pipe(1)
    assert log == ["open x", "close x True"]


def test_the_same_instance_twice_in_a_graph_opens_once():
    log: list[str] = []
    shared = Rec("s", log)
    a = Input("a")
    graph = Graph(inputs={"a": a}, outputs={"y": shared(shared(a))})
    assert graph.children() == (shared,)
    with opened(graph):
        assert graph(a=3) == {"y": 3}
    assert log == ["open s", "close s True"]


def test_graph_children_follow_the_order_it_runs():
    a = Input("a")
    first, second = Rec("first"), Rec("second")
    late = second(first(a))
    graph = Graph(inputs={"a": a}, outputs={"late": late})
    assert graph.children() == (first, second)


def test_cache_runs_its_key_first():
    inner, key = Identity(), Identity()
    assert Cache(inner, key=key).children() == (key, inner)
    assert Cache(inner).children() == (inner,)


def test_every_close_runs_when_one_fails():
    log: list[str] = []
    pipe = Sequential([Rec("a", log), FailsToClose("b", log), Rec("c", log)])
    with pytest.raises(OSError, match="cannot close b"), opened(pipe):
        pass
    assert log[3:] == ["close c True", "close b True", "close a True"]


class InterruptedClose(Rec):
    def close(self, ok: bool) -> None:
        super().close(ok)
        raise KeyboardInterrupt


def test_a_keyboard_interrupt_in_one_close_still_closes_the_rest():
    log: list[str] = []
    pipe = Sequential([Rec("a", log), InterruptedClose("b", log)])
    with pytest.raises(KeyboardInterrupt), opened(pipe):
        pass
    assert log == ["open a", "open b", "close b True", "close a True"]


def test_a_close_error_is_noted_on_the_error_of_the_block():
    log: list[str] = []
    with (
        pytest.raises(ValueError, match="boom") as info,
        opened(FailsToClose("b", log)),
    ):
        raise ValueError("boom")
    assert "cannot close b" in "".join(info.value.__notes__)


def test_an_operator_never_opened_runs_as_before():
    log: list[str] = []
    assert Sequential([Rec("a", log)])(5) == 5
    assert log == []


def _records(value: Any) -> list[dict[str, Any]]:
    """The nested operator records of a config, without entering them."""
    if isinstance(value, dict):
        if {"module", "class", "config"} <= value.keys():
            return [value]
        return [r for v in value.values() for r in _records(v)]
    if isinstance(value, (list, tuple)):
        return [r for v in value for r in _records(v)]
    return []


def _key(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, default=repr)


#: Containers that are not in the round-trip gate (``forbid_in_yaml``), and
#: shapes of gate operators whose gate case leaves a child out.
_UNSAVED = {
    "Cache with a key": lambda: Cache(Rec("inner"), key=Rec("key")),
    "Branch": lambda: Branch(lambda x: True, Rec("t"), Rec("f")),
    "Switch": lambda: Switch(lambda x: x, {1: Rec("one"), 2: Rec("two")}, Rec("d")),
    "Coalesce": lambda: Coalesce([Rec("a"), Rec("b")], is_ok=bool),
}
_SWEEP = {name: case[0] for name, case in CASES.items() if name not in SKIP}
_SWEEP.update(_UNSAVED)


@pytest.mark.parametrize("name", sorted(_SWEEP))
def test_sweep_children_are_the_operators_the_config_nests(name):
    """A container that hides a child from `children` fails here."""
    op = _SWEEP[name]()
    expected = {_key(r) for r in _records(op.get_config())}
    actual = {_key(child.state) for child in op.children()}
    assert actual == expected


@pytest.mark.parametrize("name", sorted(_SWEEP))
def test_sweep_children_are_opened_and_closed_once(name):
    op = _SWEEP[name]()
    seen: list[tuple[str, int]] = []
    for child in op.children():
        child.open = lambda c=child: seen.append(("open", id(c)))
        child.close = lambda ok, c=child: seen.append(("close", id(c)))
    with opened(op):
        pass
    ids = {id(c) for c in op.children()}
    assert sorted(i for w, i in seen if w == "open") == sorted(ids)
    assert sorted(i for w, i in seen if w == "close") == sorted(ids)


@pytest.mark.parametrize("name", sorted(n for n in CASES if n not in SKIP))
def test_g9_5_opening_changes_no_config_and_no_hash(name):
    op = CASES[name][0]()
    config, digest = (
        json.dumps(op.get_config(), sort_keys=True, default=repr),
        (pipeline_hash(op)),
    )
    with opened(op):
        pass
    assert json.dumps(op.get_config(), sort_keys=True, default=repr) == config
    assert pipeline_hash(op) == digest
