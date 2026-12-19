"""Keras-style summary() for any operator (#458)."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import pipekit_ops as pk
import pytest
from pipekit_ops import Identity, Sequential, Signature, summary
from pipekit_ops.display._summary import width

from ._emit_mock import SCENE, L, MatchedFilter, plume_graph, retrieval


DATA = Path(__file__).parent / "data"


def snapshot(name: str, text: str) -> None:
    """Compare ``text`` with ``data/<name>.txt``; write it when that is missing."""
    path = DATA / f"{name}.txt"
    if not path.exists():  # pragma: no cover - only when adding a snapshot
        path.write_text(text + "\n", encoding="utf-8")
    assert text == path.read_text(encoding="utf-8").rstrip("\n")


def test_snapshot_of_the_emit_retrieval_collapsed() -> None:
    snapshot("summary_emit_collapsed", retrieval().summary(SCENE))


def test_snapshot_of_the_emit_retrieval_expanded() -> None:
    snapshot("summary_emit_expanded", retrieval().summary(SCENE, expand_nested=True))


def test_snapshot_of_the_plume_graph() -> None:
    wind = Signature(
        dims=(("time", 24), ("y", 8), ("x", 8)),
        dtype="float64",
        carrier="Dataset",
        extras={"units": "m s⁻¹"},
    )
    snapshot(
        "summary_plume_graph", plume_graph().summary({"scene": SCENE, "wind": wind})
    )


def test_every_row_has_the_same_visible_width_with_wide_characters() -> None:
    sig = Signature(
        dims=(("band", 3), ("y", 2)), dtype="float32", extras={"units": L, "grid": "雨"}
    )
    for text in (
        retrieval().summary(SCENE, expand_nested=True),
        Sequential([Identity(name="風")]).summary(sig),
    ):
        table = [line for line in text.splitlines() if line[:1] in "┏┃┡│├└"]
        assert len({width(line) for line in table}) == 1, text


def test_the_text_is_the_same_with_and_without_rich(monkeypatch) -> None:
    pytest.importorskip("rich")
    with_rich = retrieval().summary(SCENE, expand_nested=True)
    real_import = builtins.__import__

    def no_rich(name, *args, **kwargs):
        if name == "rich" or name.startswith("rich."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rich)
    for name in [m for m in sys.modules if m == "rich" or m.startswith("rich.")]:
        monkeypatch.delitem(sys.modules, name)
    assert retrieval().summary(SCENE, expand_nested=True) == with_rich


def test_colour_adds_ansi_codes_and_nothing_else() -> None:
    pytest.importorskip("rich")
    plain = summary(retrieval(), SCENE)
    coloured = summary(retrieval(), SCENE, color=True)
    assert "\x1b[" in coloured
    import re

    assert re.sub(r"\x1b\[[0-9;]*m", "", coloured) == plain


def test_columns_pick_and_order_the_columns() -> None:
    text = retrieval().summary(SCENE, columns=("shape", "params"))
    header = text.splitlines()[2]
    assert header.split("┃")[1:-1] == [
        " Operator (type)                ",
        " Shape                  ",
        " Params ",
    ]
    with pytest.raises(ValueError, match="unknown column"):
        retrieval().summary(SCENE, columns=("colour",))


def test_line_length_shortens_the_text_columns() -> None:
    text = retrieval().summary(SCENE, columns=("shape", "params"), line_length=48)
    table = [line for line in text.splitlines() if line[:1] in "┏┃┡│└"]
    assert all(width(line) <= 48 for line in table)
    assert "…" in text
    # a table that cannot shrink that far keeps every column readable
    narrow = retrieval().summary(SCENE, line_length=10)
    assert "Operator (type)" in narrow


def test_print_fn_gets_each_line_and_the_text_is_still_returned() -> None:
    lines: list[str] = []
    text = retrieval().summary(SCENE, print_fn=lines.append)
    assert lines == text.splitlines()


def test_a_single_operator_and_an_unknown_signature() -> None:
    text = MatchedFilter().summary()
    assert 'MatchedFilter "matched_filter"' in text
    assert "│ matched_filter (MatchedFilter) │ ?" in text
    assert "Fitted: not yet" in text


def test_the_footer_totals_params_fitted_backends_and_hash() -> None:
    footer = retrieval().summary(SCENE).splitlines()[-2:]
    assert footer[0] == (
        " Operators: 6 in 1 group   Params: 11 (3 set)   "
        "Fitted: 60,762 values (474.7 KiB)"
    )
    assert footer[1].startswith(" Backends: dask, jax, numpy   Hash: ")


def test_line_length_keeps_shrinking_columns_above_their_minimum() -> None:
    sig = pk.Signature(dims=(("abcdefgh", 123),))
    text = pk.Sequential([pk.Identity()]).summary(
        sig, columns=("shape",), line_length=33
    )
    table = [line for line in text.splitlines() if line[:1] in "┏┃┡│└"]
    assert max(len(line) for line in table) <= 33


def test_a_graph_subclass_keeps_its_connections_and_outputs() -> None:
    class MyGraph(pk.Graph):
        pass

    x = pk.Input("x")
    graph = MyGraph(inputs={"x": x}, outputs={"out": pk.Identity()(x)})
    text = graph.summary(SCENE)
    assert "Connected to" in text
    assert "→ out" in text


def test_fitted_state_that_cannot_be_counted_still_reads_as_fitted() -> None:
    class Learns(pk.Operator):
        def fit(self, x: object) -> Learns:
            self.model_ = object()
            return self

        def _apply(self, x: object) -> object:
            return x

    op = Learns().fit(None)
    assert op.is_fitted
    text = op.summary()
    assert "Fitted: yes" in text
    assert "not yet" not in text


def test_a_sequential_subclass_lists_its_steps() -> None:
    class Pipeline(pk.Sequential):
        pass

    text = Pipeline({"a": pk.Identity(), "b": pk.Identity()}).summary()
    assert "a (Identity)" in text and "b (Identity)" in text
    assert "Operators: 2" in text
