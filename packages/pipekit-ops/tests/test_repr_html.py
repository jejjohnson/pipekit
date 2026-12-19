"""The notebook view: ``_repr_html_`` and ``display.html`` (#460)."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest
from pipekit_ops import Identity, set_display
from pipekit_ops.display import html
from pipekit_ops.display._html import THEMES

from ._emit_mock import SCENE, plume_graph, retrieval


DATA = Path(__file__).parent / "data"


def _snapshot(text: str, name: str) -> None:
    path = DATA / f"{name}.html"
    if not path.exists():
        path.write_text(text + "\n", encoding="utf-8")
    assert text + "\n" == path.read_text(encoding="utf-8")


def test_html_snapshot_of_the_mock_pipeline() -> None:
    _snapshot(html(retrieval(), SCENE), "html_emit")


def test_html_snapshot_of_the_plume_graph() -> None:
    _snapshot(html(plume_graph(), {"scene": SCENE}), "html_plume_graph")


class _Visible(HTMLParser):
    """Collect the text a browser shows when every ``<style>`` is dropped."""

    VOID = frozenset({"br", "hr", "img", "input", "meta", "link", "wbr", "col"})

    def __init__(self) -> None:
        super().__init__()
        self.stack: list[tuple[str, bool]] = []
        self.shown: list[str] = []
        self.hidden_text: list[str] = []

    def _hidden(self) -> bool:
        return any(hidden for _, hidden in self.stack)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.VOID:
            return
        names = dict(attrs)
        self.stack.append((tag, tag == "style" or "hidden" in names))

    def handle_endtag(self, tag: str) -> None:
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data: str) -> None:
        (self.hidden_text if self._hidden() else self.shown).append(data)


def test_without_styles_the_text_summary_shows_and_the_view_does_not() -> None:
    op = retrieval()
    page = html(op, SCENE)
    parser = _Visible()
    parser.feed(page)
    shown = "".join(parser.shown)
    assert "emit_ch4_retrieval" in shown
    assert "┏" in shown  # the box-drawn summary, readable as it is
    assert "matched_filter" in shown
    # the rich view is there for browsers that run the styles
    assert "pk-view" in page
    assert "parameter" in "".join(parser.hidden_text)


def test_the_fallback_is_the_text_summary() -> None:
    op = retrieval()
    page = html(op, SCENE)
    pre = re.search(r'<pre class="pk-fallback">(.*?)</pre>', page, re.S)
    assert pre is not None
    assert "Fitted:" in pre.group(1)


def _luminance(colour: str) -> float:
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


PAIRS = [
    ("--pk-fg", "--pk-bg"),
    ("--pk-fg", "--pk-box"),
    ("--pk-fg", "--pk-chip"),
    ("--pk-muted", "--pk-bg"),
    ("--pk-muted", "--pk-box"),
    ("--pk-set-fg", "--pk-set"),
    ("--pk-fit", "--pk-box"),
    ("--pk-change", "--pk-chip"),
]


@pytest.mark.parametrize("theme", sorted(THEMES))
@pytest.mark.parametrize(("fg", "bg"), PAIRS)
def test_theme_text_meets_wcag_aa(theme: str, fg: str, bg: str) -> None:
    colours = THEMES[theme]
    assert _contrast(colours[fg], colours[bg]) >= 4.5, (theme, fg, bg)


def test_repr_html_follows_the_style_setting() -> None:
    op = Identity()
    assert op._repr_html_() is not None
    previous = set_display(style="text")
    try:
        assert op._repr_html_() is None
    finally:
        set_display(**previous)


def test_user_text_is_escaped() -> None:
    op = Identity(name="<b>x</b>")
    page = html(op)
    assert "<b>x</b>" not in page
    assert "&lt;b&gt;x&lt;/b&gt;" in page


def test_a_root_container_shows_its_own_settings() -> None:
    from pipekit_ops import Cache

    page = html(Cache(Identity(), store="scratch"))
    view = page.split('class="pk-view"', 1)[1]
    assert "store" in view and "scratch" in view


def test_a_graph_subclass_renders_as_a_graph() -> None:
    from pipekit_ops import Graph, Input

    class MyGraph(Graph):
        pass

    x = Input("x")
    mine = html(MyGraph(inputs={"x": x}, outputs={"out": Identity()(x)}), SCENE)
    assert "→ out ← identity" in mine  # the graph's named output


def test_the_fitted_badge_waits_for_every_step_that_learns() -> None:
    from pipekit_ops import Sequential

    from ._emit_mock import MatchedFilter

    pipe = Sequential([MatchedFilter().fit(None), MatchedFilter()])
    assert pipe.is_fitted is False
    assert "fitted ✓" not in html(pipe)
    pipe[1].fit(None)
    assert "fitted ✓" in html(pipe)


def test_a_sequential_subclass_renders_in_order() -> None:
    from pipekit_ops import Sequential

    class Pipeline(Sequential):
        pass

    mine = html(Pipeline({"a": Identity(), "b": Identity()}))
    plain = html(Sequential({"a": Identity(), "b": Identity()}))
    assert ('class="pk-row"' in mine) == ('class="pk-row"' in plain)
