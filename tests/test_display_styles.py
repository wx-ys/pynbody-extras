"""The two repr styles, and the GitHub-safety of ``simple``.

``rich`` is the notebook card; ``simple`` is what a notebook shows once it is pushed
to GitHub, whose renderer sanitizes HTML output.  Every object here is described
once as a :class:`~pynbodyext.calculate.display.Card`, so these tests check
the two renderers rather than each object's markup.
"""

from __future__ import annotations

import asyncio
import warnings
from html.parser import HTMLParser

import pytest
from calculate_helpers import make_pipeline, make_sim

from pynbodyext.calculate import display
from pynbodyext.calculate.display import (
    SIMPLE_HTML_TAGS,
    Badge,
    Card,
    Code,
    Fields,
    Metrics,
    Pre,
    Section,
    Table,
    get_repr_style,
    register_repr_style,
    repr_style,
    reset_repr_style,
    set_repr_style,
)


class _TagCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[str] = []
        self.attributes: list[tuple[str, list[tuple[str, str | None]]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        if attrs:
            self.attributes.append((tag, attrs))

    handle_startendtag = handle_starttag


def _renderables() -> list[object]:
    """One of every notebook-facing object of the calculator framework."""
    from pynbodyext.calculate import RunOptions
    from pynbodyext.calculate.display import TextReport
    from pynbodyext.calculate.result.result import ErrorInfo
    from pynbodyext.filters import FamilyFilter, Sphere
    from pynbodyext.properties import ParamContain

    pipeline = make_pipeline()
    result = pipeline.run(make_sim())
    result.warnings.append("synthetic <warning> & co")
    result.errors.append(ErrorInfo(error_type="RuntimeError", message="boom <b>", traceback_text="Traceback ..."))
    return [
        pipeline,
        ParamContain().filter(Sphere("30 kpc") & FamilyFilter("star")),
        result,
        result.get_named("m"),
        result.provenance,
        result.perf_summary,
        result.named,
        result.named_values,
        result.warnings,
        result.errors,
        result.errors[0],
        result.reports,
        result.diagnostics,
        result.observations,
        result.execution_tree,
        pipeline.dependency_tree,
        RunOptions(),
        TextReport("Report", "line <1>\nline 2"),
    ]


def test_simple_html_passes_the_github_sanitizer() -> None:
    """``simple`` emits only allow-listed tags, and no attributes at all.

    GitHub strips ``<style>``, ``class``/``style`` attributes and most layout tags
    from notebook output, which turns the rich card into an unstyled jumble.  The
    simple renderer must stay inside the subset that survives untouched.
    """
    for obj in _renderables():
        with repr_style("simple"):
            html = obj._repr_html_()
        parser = _TagCollector()
        parser.feed(html)
        name = type(obj).__name__
        assert parser.tags, name
        assert set(parser.tags) <= SIMPLE_HTML_TAGS, (name, sorted(set(parser.tags) - SIMPLE_HTML_TAGS))
        assert parser.attributes == [], (name, parser.attributes[:3])


def test_simple_html_escapes_values() -> None:
    """Values are text: markup in a message must not reach the page as markup."""
    result = _renderables()[2]
    with repr_style("simple"):
        warnings = result.warnings._repr_html_()
        errors = result.errors._repr_html_()
    assert "<b>" not in errors and "boom &lt;b&gt;" in errors
    assert "<warning>" not in warnings and "synthetic &lt;warning&gt; &amp; co" in warnings


def test_simple_html_preserves_literal_text_in_visible_names() -> None:
    pipeline = make_pipeline("r < 3 & blue")
    result = pipeline.run(make_sim())
    with repr_style("simple"):
        for obj in (result, result.root):
            assert "r &lt; 3 &amp; blue" in obj._repr_html_()


def test_both_styles_render_every_object() -> None:
    for obj in _renderables():
        for style in ("rich", "simple"):
            with repr_style(style):
                bundle = obj._repr_mimebundle_()
            assert set(bundle) == {"text/plain", "text/html"}, type(obj).__name__
            assert bundle["text/html"]


def test_plain_only_bundle_never_builds_html_reports(monkeypatch) -> None:
    def unexpected(self):
        raise AssertionError("built an unrequested notebook card")

    for obj in _renderables():
        with monkeypatch.context() as patch:
            patch.setattr(type(obj), "_repr_card", unexpected)
            assert set(obj._repr_mimebundle_(include={"text/plain"})) == {"text/plain"}
            assert set(obj._repr_mimebundle_(exclude={"text/html"})) == {"text/plain"}
            assert obj._repr_mimebundle_(include={"text/html"}, exclude={"text/html"}) == {}


def test_unknown_style_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown repr style"):
        set_repr_style("fancy")
    with pytest.raises(ValueError, match="unknown repr style"), repr_style("fancy"):
        pytest.fail("accepted an unknown style")
    assert get_repr_style() == "rich"


def test_repr_style_context_manager_restores_the_previous_style() -> None:
    assert get_repr_style() == "rich"
    with repr_style("simple"):
        assert get_repr_style() == "simple"
        with repr_style("rich"):
            assert get_repr_style() == "rich"
        assert get_repr_style() == "simple"
    assert get_repr_style() == "rich"


def test_task_created_inside_repr_style_keeps_its_own_override() -> None:
    async def read_style():
        return get_repr_style()

    async def inherited_style():
        with repr_style("simple"):
            task = asyncio.create_task(read_style())
        return get_repr_style(), await task

    assert asyncio.run(inherited_style()) == ("rich", "simple")


def test_set_repr_style_is_session_wide() -> None:
    set_repr_style("simple")
    try:
        assert get_repr_style() == "simple"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert "<style>" not in make_pipeline()._repr_html_()
    finally:
        reset_repr_style()
    assert "<style>" in make_pipeline()._repr_html_()


def _sample_card() -> Card:
    return Card(
        "Sample",
        [("status", Badge("ok", "ok")), ("hash", Code("abc123")), ("pair", (Code("1"), Badge("default")))],
        [
            Metrics([("nodes", 3)], strip=True),
            Section("Inline", [Fields([("a", 1)]), Table(["x", "y"], [[1, 2]])], collapsible=False),
            Section("Folded", [Pre("text")]),
            Section("Drill", [Pre("hidden in simple")], attr="drill"),
        ],
    )


def test_builtin_renderers_share_block_dispatch() -> None:
    """Adding a block must take both built-in styles through the same dispatch."""
    assert display.RichRenderer.block is display.SimpleRenderer.block
    assert display.RichRenderer.blocks is display.SimpleRenderer.blocks


def test_nested_custom_blocks_keep_escaping_and_drilldown_policy() -> None:
    class Note(Pre):
        pass

    calls = []

    def details() -> Note:
        calls.append("body")
        return Note("<script>hidden</script>")

    card = Card(
        "Notes",
        blocks=[Section("Outer & inner", [Note("<img>"), Section.drilldown("Detail", "detail", details, open=True)])],
    )
    simple = card.html("simple")
    assert calls == []
    assert simple == (
        "<h4>Notes</h4><h5>Outer &amp; inner</h5><pre>&lt;img&gt;</pre>"
        "<p><strong>Details:</strong> <code>.detail</code></p>"
    )

    rich = card.html("rich")
    assert calls == ["body"]
    assert "<summary>Outer &amp; inner</summary>" in rich
    assert "&lt;img&gt;" in rich
    assert " open><summary>Detail</summary>" in rich
    assert "&lt;script&gt;hidden&lt;/script&gt;" in rich
    assert "<img>" not in rich and "<script>" not in rich


@pytest.mark.parametrize("renderer", [display.RichRenderer, display.SimpleRenderer])
def test_block_dispatch_respects_overrides_and_rejects_unknown_blocks(renderer) -> None:
    class Custom(renderer):
        def pre(self, block: Pre) -> str:
            return super().pre(Pre(f"note: {block.text}"))

    custom = Custom()
    assert "note: &lt;body&gt;" in custom.blocks([Section("Nested", [Pre("<body>")])])
    with pytest.raises(TypeError, match="unsupported card block"):
        custom.block(object())


def test_the_simple_card_inlines_sections_without_an_attribute() -> None:
    html = _sample_card().html("simple")
    assert "<h5>Inline</h5>" in html
    assert "<h5>Folded</h5>" in html
    assert "hidden in simple" not in html
    assert html.endswith("<p><strong>Details:</strong> <code>.drill</code></p>")


def test_the_rich_card_folds_collapsible_sections() -> None:
    html = _sample_card().html("rich")
    assert html.startswith(display.HTML_STYLE)
    assert "<summary>Folded</summary>" in html
    assert "<summary>Drill</summary>" in html
    assert "hidden in simple" in html
    assert "pynbodyext-calc-badge-ok" in html


def test_card_lists_nested_drilldowns() -> None:
    card = Card("Nested", blocks=[Section("Outer", [Section("Inner", [Pre("x")], attr="inner")], attr="outer")])
    assert card.drilldown_attrs() == ("outer", "inner")


def test_detail_override_is_nested_and_independent_of_report_access() -> None:
    recipe = make_pipeline()
    result = recipe.run(make_sim())
    tree = recipe.dependency_tree
    report = result.execution_tree
    with pytest.raises(ValueError, match="unknown repr details"), repr_style("rich", details="large"):
        pass
    with repr_style("rich", details="summary"):
        assert "<code>.dependency_tree</code>" in recipe._repr_html_()
        assert "<code>.execution_tree</code>" in result._repr_html_()
        assert recipe.dependency_tree == tree and result.execution_tree == report
        with repr_style("simple"):
            assert ".to_signature().pretty()" in recipe._repr_html_()
        with repr_style("rich", details="auto"):
            assert "<summary>Signature</summary>" in recipe._repr_html_()
        assert "<summary>Signature</summary>" not in recipe._repr_html_()
    assert "<summary>Signature</summary>" in recipe._repr_html_()
    assert "<summary>Execution tree</summary>" in result._repr_html_()


def test_detail_mode_cannot_change_recipe_key_order_or_signature() -> None:
    from pynbodyext.calculate import Pipeline
    from pynbodyext.calculate.nodes.expr import ConstantProperty
    from pynbodyext.calculate.result.signature import calculator_to_signature
    from pynbodyext.properties import ParamSum

    # Mapping keys are sorted by repr. Two identical-sized pipelines with
    # different output names must retain their ordering in every display mode.
    a = Pipeline({"z": ParamSum("mass")})
    b = Pipeline({"a": ParamSum("mass")})
    recipe = ConstantProperty({a: 1, b: 2})
    expected = calculator_to_signature(recipe).hash
    original = repr(a)
    for mode in ("summary", "full", "auto"):
        with repr_style("rich", details=mode):
            assert calculator_to_signature(recipe).hash == expected
            assert repr(a) == original


def test_a_style_can_be_registered() -> None:
    class Upper:
        def card(self, card: Card) -> str:
            return card.title.upper()

    for name in ("upper", "github"):
        register_repr_style(name, Upper())
        try:
            with repr_style(name):
                assert make_pipeline()._repr_html_() == "PIPELINE"
        finally:
            display._RENDERERS.pop(name)
