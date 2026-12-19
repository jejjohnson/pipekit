"""Changed-only repr, _repr_pretty_ and card() (#459)."""

from __future__ import annotations

import pipekit_ops
import pytest
from pipekit_ops import (
    Identity,
    Operator,
    Sequential,
    pipeline_hash,
    set_display,
)
from pipekit_ops.display import card, pretty

from . import test_gate_a1_round_trip as gate
from ._emit_mock import MatchedFilter, Regrid, Rescale, plume_graph, retrieval
from .test_gate_a1_round_trip import CASES, ROUND_TRIPPABLE, SKIP


#: built-in operators whose repr was never something ``eval`` reads back
NOT_EVAL = {
    "Graph": "prints its inputs and outputs, not its wiring",
    "Fanout": "prints its branch names, not its branches",
    "Retry": "holds exception classes",
    "Try": "holds exception classes",
    "Quarantine": "holds exception classes",
}


@pytest.fixture(autouse=True)
def _defaults():
    before = set_display(changed_only=True, style="html")
    yield
    set_display(**before)


def test_the_default_repr_shows_only_changed_settings() -> None:
    assert repr(MatchedFilter(n_clusters=8)) == "MatchedFilter()"
    assert repr(MatchedFilter(n_clusters=4)) == "MatchedFilter(n_clusters=4)"
    assert repr(Regrid(crs="EPSG:32611", res=60.0)) == (
        "Regrid(crs='EPSG:32611', res=60.0)"
    )
    # a list in the config equals a tuple default
    assert repr(MatchedFilter(window=[2.1, 2.5])) == "MatchedFilter()"


def test_an_explicit_name_is_part_of_the_repr() -> None:
    assert repr(Rescale(name="rescale_in")) == "Rescale(name='rescale_in')"
    assert repr(Sequential({"a": Identity()}, name="pre")) == (
        "Sequential({'a': Identity()}, name='pre')"
    )


def _old_repr(op: Operator) -> str:
    """The repr before this change: every config value, in order."""
    params = ", ".join(f"{k}={v!r}" for k, v in op.get_config().items())
    return f"{type(op).__name__}({params})"


@pytest.mark.parametrize("name", ROUND_TRIPPABLE)
def test_with_changed_only_off_the_repr_is_what_it_was(name: str) -> None:
    if name in SKIP:
        pytest.skip(SKIP[name])
    set_display(changed_only=False)
    op = CASES[name][0]()
    if type(op).__repr__ is not Operator.__repr__:
        pytest.skip("a repr of its own, which this change does not touch")
    assert repr(op) == _old_repr(op)


def test_with_changed_only_off_a_pipeline_prints_every_setting() -> None:
    set_display(changed_only=False)
    text = repr(Sequential([Rescale(), MatchedFilter()]))
    assert text == (
        "Sequential([Rescale(scale=0.0001, offset=0.0), "
        "MatchedFilter(target='ch4', n_clusters=8, window=(2.1, 2.5))])"
    )


@pytest.mark.parametrize("name", ROUND_TRIPPABLE)
def test_eval_of_the_repr_rebuilds_an_equal_builtin_operator(name: str) -> None:
    if name in SKIP or name in NOT_EVAL:
        pytest.skip(SKIP.get(name) or NOT_EVAL[name])
    op = CASES[name][0]()
    names = {**vars(pipekit_ops), **vars(gate)}
    rebuilt = eval(repr(op), names)
    assert rebuilt.state == op.state


def test_hashes_and_saved_states_do_not_read_the_repr() -> None:
    pipe = retrieval()
    before = pipeline_hash(pipe), pipekit_ops.dumps(pipe)
    set_display(changed_only=False)
    assert (pipeline_hash(pipe), pipekit_ops.dumps(pipe)) == before


def test_set_display_checks_the_style_and_returns_what_was() -> None:
    with pytest.raises(ValueError, match="style"):
        set_display(style="svg")
    before = set_display(changed_only=False, style="text")
    assert before == {"changed_only": True, "style": "html"}
    assert set_display()["style"] == "text"


def test_pretty_nests_steps_under_their_names() -> None:
    assert pretty(retrieval()) == "\n".join(
        [
            "Sequential[emit_ch4_retrieval](",
            "  (preprocess): Sequential(",
            "    (rescale): Rescale()",
            "    (bad_bands): BadBandMask()",
            "    (regrid): Regrid(crs='EPSG:32611', res=60.0)",
            "  )",
            "  (interpolate): Interpolate()",
            "  (matched_filter): MatchedFilter()  # fitted ✓",
            "  (threshold): Threshold(alpha_thr=750.0)",
            ")",
        ]
    )


def test_pretty_draws_a_graph_with_its_wiring() -> None:
    text = pretty(plume_graph())
    assert "(wind_at): WindAt()  # ← wind, detector" in text
    assert text.splitlines()[-2] == "  → emission=quantify"


def test_ipython_uses_the_pretty_form() -> None:
    class Printer:
        def __init__(self) -> None:
            self.out = ""

        def text(self, value: str) -> None:
            self.out += value

    printer = Printer()
    retrieval()._repr_pretty_(printer, False)
    assert printer.out == pretty(retrieval())


def test_card_lists_every_parameter_with_its_type_state_and_fitted_attributes() -> None:
    text = retrieval()["matched_filter"].card()
    assert text.splitlines() == [
        "matched_filter (MatchedFilter)  tests._emit_mock  backends: numpy, jax",
        "  target      str    = 'ch4'       default  The gas.",
        "  n_clusters  int    = 8           default  How many background clusters.",
        "  window      tuple  = (2.1, 2.5)  default  The fitting window, in µm.",
        "  fitted  mean_  (246,) float64  246 values",
        "          cov_   (246, 246) float64  60,516 values",
    ]


def test_card_of_a_pipeline_lists_every_operator_by_path() -> None:
    text = card(retrieval())
    assert "preprocess.regrid (Regrid)  tests._emit_mock" in text
    assert "  res  float | None  = 60.0          set  " in text
    assert text.count("(") >= 7
    assert "  fitted  not yet" in MatchedFilter().card()


def test_a_shared_named_step_prints_a_repr_that_rebuilds() -> None:
    from pipekit_ops import Identity, Sequential

    shared = Identity(name="same")
    for pipe in (Sequential({"a": shared, "b": shared}), Sequential([shared, shared])):
        text = repr(pipe)
        rebuilt = eval(text, {"Identity": Identity, "Sequential": Sequential})
        assert list(rebuilt.named_children()) == list(pipe.named_children())
    joined = shared | shared
    assert list(eval(repr(joined)).named_children()) == ["same", "same_1"]


def test_a_keyed_step_keeps_its_own_repr() -> None:
    from pipekit_ops import AllOf, EveryN, Sequential

    pipe = Sequential({"due": AllOf(EveryN(2), EveryN(3))})
    text = repr(pipe)
    assert "AllOf(EveryN(" in text
    rebuilt = eval(text, {"AllOf": AllOf, "EveryN": EveryN, "Sequential": Sequential})
    assert repr(rebuilt) == text
