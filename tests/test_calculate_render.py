"""Characterization tests for the calculator result presentation layer.

These pin the *stable, deterministic* text output of the result and node
repr/report layer (``calculate/result/repr.py`` and the report helpers that
back it).  They exist so the presentation layer can be refactored safely: any
change to a rendered string that users see will be caught here, while timing- and
address-dependent fields are asserted only structurally.
"""

from __future__ import annotations

import re
import sys
from itertools import pairwise

from calculate_helpers import MassSum, RBelow, make_pipeline, make_sim

from pynbodyext.calculate.result.repr import ResultRepr


def _result():
    return make_pipeline().run(make_sim())


def test_result_repr_is_stable() -> None:
    """repr(Result) must not change when the presentation layer is refactored."""
    result = _result()
    assert repr(result) == "Result(value=dict, ok=True, nodes=4, named=('p', 'm', 't'), observations=4)"


def test_result_node_repr_is_stable() -> None:
    """The first node's repr must pin the label/kind/status/value surface."""
    result = _result()
    node = result.get_named("p")
    text = ResultRepr.result_node_repr(node)
    assert text == "ResultNode(label='p', kind='combined', status='ok', value={'m': 10.0, 't': 20.0}, children=2)"


def test_node_tree_is_stable() -> None:
    """The tree report must pin the exact relationship/dependency rendering."""
    result = _result()
    assert result.report_node_tree() == (
        "p<combined>\n"
        "├─ MassSum<property>\n"
        "│  └─ RBelow<filter>\n"
        "└─ TempMean<property>\n"
        "   └─ RBelow<filter>"
    )


def test_tree_renderers_share_the_truncation_wording() -> None:
    """All three trees describe an elided subtree the same way.

    The dependency tree, the node tree and the execution tree each truncate on
    ``max_depth``; they must agree on both the wording and what counts as a
    hidden node. The pipeline shares one filter between its two outputs, so the
    three are expected to count it once.
    """
    from pynbodyext.calculate.nodes._tree import render_tree
    from pynbodyext.calculate.result.query import ResultQuery

    pipeline = make_pipeline()
    result = pipeline.run(make_sim())
    hidden = "... 3 nodes hidden"

    assert hidden in render_tree(pipeline, max_depth=0)
    assert hidden in ResultQuery.node_tree(result, max_depth=0)
    assert hidden in ResultQuery.execution_tree(result, max_depth=0)


def _strip_execution_metadata(line: str) -> str:
    """Drop the ``  [time; cache=...]`` suffix an execution-tree line carries."""
    return line.split("  [", 1)[0]


def test_tree_lines_asks_for_each_lines_children_at_most_once() -> None:
    """``tree_lines`` must not call ``children`` twice for the same line (BUG-0001).

    The execution tree keeps walk state in its callbacks; a second
    ``children(root)`` call used to see that state and return no children.
    """
    from pynbodyext.calculate.display import tree_lines

    graph = {"root": ["a", "b"], "a": ["leaf"], "b": ["leaf"], "leaf": []}
    calls: list[str] = []

    def children(node: str) -> list[str]:
        calls.append(node)
        return graph[node]

    lines = tree_lines("root", children=children, label=str, hidden=lambda nodes: f"... {len(nodes)} hidden")

    assert lines == ["root", "├─ a", "│  └─ leaf", "└─ b", "   └─ leaf"]
    assert sorted(calls) == ["a", "b", "leaf", "leaf", "root"]


def test_execution_tree_renders_the_whole_graph() -> None:
    """The execution tree has the node tree's shape, not just its root (BUG-0001)."""
    result = _result()
    execution = str(result.execution_tree).splitlines()
    node_tree = result.report_node_tree().splitlines()

    assert len(execution) == len(node_tree) == 5
    assert [_strip_execution_metadata(line) for line in execution] == node_tree
    for name in ("MassSum", "TempMean", "RBelow"):
        assert name in "\n".join(execution)
    # The shared filter is rendered on both branches; the second time as a hit.
    rbelow = [line for line in execution if "RBelow" in line]
    assert len(rbelow) == 2
    assert rbelow[1].endswith("[cache=hit]")


def test_execution_tree_truncates_like_the_node_tree() -> None:
    """A ``max_depth`` cut keeps the same lines as the node tree (BUG-0001).

    ``max_depth=1`` folds everything under the root into one hidden line;
    ``max_depth=2`` shows the root's children and folds the filters below them.
    Before the fix the execution tree rendered only the root line for both.
    """
    from pynbodyext.calculate.result.query import ResultQuery

    result = _result()
    for max_depth, expected_lines, expected_hidden in ((1, 2, 1), (2, 5, 2)):
        execution = ResultQuery.execution_tree(result, max_depth=max_depth).splitlines()
        node_tree = ResultQuery.node_tree(result, max_depth=max_depth).splitlines()

        assert len(node_tree) == expected_lines, node_tree
        assert len(execution) == expected_lines, execution
        assert sum("hidden" in line for line in execution) == expected_hidden, execution


def test_execution_tree_expands_a_shared_subtree_once() -> None:
    """A shared node with children is walked once; a repeat is a childless hit."""
    from pynbodyext.calculate import Pipeline

    shared = MassSum().filter(RBelow(5.0))
    result = Pipeline({"a": shared, "b": shared * 2}, name="p").run(make_sim())
    execution = str(result.execution_tree).splitlines()
    node_tree = result.report_node_tree().splitlines()

    # The node tree repeats the shared subtree; the execution tree does not.
    assert sum("RBelow" in line for line in node_tree) == 2
    assert sum("RBelow" in line for line in execution) == 1
    # Its first occurrence is expanded; the repeat is a hit with nothing under it.
    mass_sum = [index for index, line in enumerate(execution) if "MassSum<" in line]
    assert len(mass_sum) == 2
    first, repeat = mass_sum
    assert not execution[first].endswith("[cache=hit]")
    assert "RBelow" in execution[first + 1]
    assert execution[repeat].endswith("[cache=hit]")
    assert all("RBelow" not in line for line in execution[repeat + 1 :])


def test_rich_card_execution_tree_shows_the_child_nodes() -> None:
    """The rich card's Execution tree ``<pre>`` lists the children, not only the root."""
    from pynbodyext.calculate.display import repr_style

    result = _result()
    with repr_style("rich"):
        html = result._repr_html_()

    section = html.split("Execution tree</", 1)[1]
    pre = re.search(r"<pre[^>]*>(.*?)</pre>", section, re.DOTALL)
    assert pre is not None
    for name in ("MassSum", "TempMean", "RBelow"):
        assert name in pre.group(1)


def test_execution_tree_beyond_the_recursion_limit_is_rendered_only_on_demand() -> None:
    from pynbodyext.calculate.display import HTML_STYLE, repr_style
    from pynbodyext.calculate.result.result import Result, ResultNode

    nodes = [
        ResultNode(str(i), kind="property", signature=(), name=f"level-{i}")
        for i in range(sys.getrecursionlimit() + 1)
    ]
    for parent, child in pairwise(nodes):
        parent.children.append(child.node_id)
    result = Result(value=0, root=nodes[0], nodes={node.node_id: node for node in nodes})

    bundle = result._repr_mimebundle_()
    html = bundle["text/html"]
    assert len(html) < len(HTML_STYLE) + 4096
    assert nodes[-1].name not in html and "<code>.execution_tree</code>" in html
    assert f"nodes={len(nodes)}" in bundle["text/plain"]
    last = f"{nodes[-1].name}&lt;property&gt;"
    assert last in result.execution_tree._repr_html_()
    with repr_style("rich", details="full"):
        assert last in result._repr_html_()
    assert result._repr_html_() == html


def test_wide_pipeline_does_not_copy_outputs_or_encode_hidden_details(monkeypatch) -> None:
    from pynbodyext.calculate import Pipeline
    from pynbodyext.calculate.display import HTML_STYLE, repr_style
    from pynbodyext.calculate.result import signature

    shared = MassSum()
    recipe = Pipeline({f"field-{i}": shared for i in range(1000)}, name="wide <grid>")
    assert len(recipe.children()) == 1
    before = recipe.signature_hash()
    with repr_style("rich", details="full"):
        assert "field-999" in recipe._repr_html_()

    def unexpected(*args, **kwargs):
        raise AssertionError("summary expanded a recipe")

    with monkeypatch.context() as patch:
        for attr in ("declared_dependencies", "_repr_init_text", "_repr_summary_rows", "to_signature"):
            patch.setattr(Pipeline, attr, unexpected)
        patch.setattr(Pipeline, "dependency_tree", property(unexpected))
        patch.setattr(signature, "calculator_parameter_rows", unexpected)
        for style in ("rich", "simple"):
            with repr_style(style):
                bundle = recipe._repr_mimebundle_()
                assert "outputs=1000" in bundle["text/plain"]
                assert len(bundle["text/plain"]) < 160
                html = bundle["text/html"]
                assert "wide &lt;grid&gt;" in html and "field-999" not in html
                assert "<code>.dependency_tree</code>" in html and ".to_signature().pretty()" in html
                assert len(html) < len(HTML_STYLE) + 2048
    assert recipe.signature_hash() == before
    assert "MassSum" in recipe.dependency_tree


def test_graph_budget_counts_shared_inputs_scope_and_depth_before_formatting(monkeypatch) -> None:
    from pynbodyext.calculate import CalculatorBase
    from pynbodyext.calculate.runtime.scopes import ScopeSpec

    repeated = MassSum()
    deep = MassSum()
    filt = RBelow(2.0)
    for _ in range(8):
        repeated = repeated - repeated
        filt = filt & filt
    for _ in range(32):
        deep = -deep
    assert len(repeated.children()) == 1
    roots = [repeated, deep, MassSum().filter(filt), RBelow(repeated)]

    def unexpected(*args, **kwargs):
        raise AssertionError("expanded a large expression")

    monkeypatch.setattr(CalculatorBase, "to_signature", unexpected)
    monkeypatch.setattr(CalculatorBase, "_repr_init_text", unexpected)
    monkeypatch.setattr(ScopeSpec, "short_label", unexpected)
    for root in roots:
        assert "<code>.dependency_tree</code>" in root._repr_mimebundle_()["text/html"]


def test_overlapping_dynamic_declarations_do_not_multiply_a_small_graph() -> None:
    node = MassSum()
    for _ in range(7):
        node = RBelow(node)
    assert "<summary>Signature</summary>" in node._repr_html_()


def test_custom_wrappers_that_encode_children_twice_skip_payloads() -> None:
    from pynbodyext.calculate import CalculatorBase

    class Wrapper(CalculatorBase):
        def __init__(self, child):
            super().__init__()
            self.child = child

        def declared_dependencies(self):
            return [self.child]

        def signature_payload(self):
            raise AssertionError("the budget probe must not encode generic payloads")

    node = MassSum()
    for _ in range(12):
        node = Wrapper(node)
    assert "<code>.dependency_tree</code>" in node._repr_mimebundle_()["text/html"]


def test_large_chain_and_grid_keep_bounded_identifying_inputs() -> None:
    from pynbodyext.calculate import Bin1D, TransformChain
    from pynbodyext.transforms import WrapBox

    pair = TransformChain(WrapBox().named("first"), WrapBox().named("last"))
    chain = TransformChain(*([pair] * 100))
    bundle = chain._repr_mimebundle_()
    assert "first -> last -> first -> last -> ..." in bundle["text/plain"]
    assert "first -&gt; last" in bundle["text/html"]
    assert bundle["text/html"].count("first -&gt; last") == 2
    grid = Bin1D("r", nbins=25).with_active(["mass.sum"] * 100)
    text = grid._repr_mimebundle_()["text/plain"]
    assert "active=100" in text and "prop='r'" in text and "nbins=25" in text


def test_large_result_defers_reports_and_keeps_a_bounded_error_preview(monkeypatch) -> None:
    from pynbodyext.calculate.result.result import ErrorInfo

    result = _result()
    result.diagnostics["named_values"] = {f"mass{i}": i for i in range(2000)}
    result.warnings.append("warning body")
    result.errors.append(ErrorInfo(error_type="ValueError", message="<bad> " + "x" * 20000))
    result.errors.append(ErrorInfo(error_type="KeyError", message="other error"))

    def unexpected(*args, **kwargs):
        raise AssertionError("formatted a deferred report")

    with monkeypatch.context() as patch:
        for attr in ("named_values", "execution_tree", "performance", "cache"):
            patch.setattr(type(result), attr, property(unexpected))
        patch.setattr(type(result.provenance), "_display_rows", unexpected)
        patch.setattr(ResultRepr, "_result_error_rows", unexpected)
        card = result._repr_card()
        for style in ("rich", "simple"):
            html = card.html(style)
            assert "errors: 2" in html and "ValueError: &lt;bad&gt;" in html
            assert "x" * 200 not in html and "other error" not in html and "warning body" not in html
            for attr in ("named_values", "warnings", "errors", "provenance", "execution_tree", "performance", "cache"):
                assert f"<code>.{attr}</code>" in html
    assert "mass1999" in result.named_values._repr_html_()
    assert "other error" in result.errors._repr_html_()


def test_many_edges_or_cache_events_defer_even_a_small_result() -> None:
    from pynbodyext.calculate.result.result import ErrorInfo

    result = _result()
    result.root.children *= 500
    child = result.get_named("m")
    child.run.error = ErrorInfo(error_type="ValueError", message="record only")
    html = result._repr_html_()
    assert "record only" in html and "node error" in html and ".get_node(" in html
    assert "<code>.execution_tree</code>" in html and "<summary>Execution tree" not in html
    result = _result()
    result.diagnostics["cache_events"] = [None] * 500
    assert "<code>.cache</code>" in result._repr_html_()


def test_partial_cache_hits_do_not_round_to_all_or_none_in_a_summary() -> None:
    from pynbodyext.calculate.display import repr_style

    result = _result()
    with repr_style("rich", details="summary"):
        for hits, misses, rate in ((999, 2, "&gt;99%"), (2, 999, "&lt;1%"), (999, 0, "100%"), (0, 999, "0%")):
            result.perf_summary.cache_hit_count = hits
            result.perf_summary.cache_miss_count = misses
            assert f">{rate}</" in result._repr_html_()


def test_summary_contains_expected_sections() -> None:
    """Summary must keep its measured structure (stable lines) for callers."""
    result = _result()
    text = result.report_summary()
    lines = dict(line.split(":", 1) for line in text.splitlines() if ":" in line)
    assert lines["root"] == " p"
    assert lines["value_type"] == " dict"
    assert lines["nodes"] == " 4"
    assert lines["warnings"] == " 0"
    assert lines["errors"] == " 0"
    # timing counters are asserted structurally, not by exact value
    assert re.fullmatch(r"\d+\.\d+", lines["total_time_s"].strip())


def test_observer_report_lists_all_nodes_and_phases() -> None:
    """Observer report must enumerate every evaluated node and its key phases."""
    result = _result()
    text = result.report_observer()
    # all three nodes + the combined root appear as row heads
    for name in ("RBelow", "MassSum", "TempMean"):
        assert name in text
    assert "calculate" in text
    assert "resolve_params" in text
    assert "Reads" in text and "Dirty" in text


def test_perf_summary_is_reachable() -> None:
    """Perf table helper must render a non-empty header/rows for a run."""
    result = _result()
    from pynbodyext.calculate.result import reports

    table = reports.perf_table(result)
    assert table  # non-empty
    assert "Total" in table or "phase" in table.lower()


def test_view_object_html_renders_sections_in_simple() -> None:
    from pynbodyext.calculate.display import ViewObject, repr_style

    class Dummy(ViewObject):
        def _summary(self):
            return "Dummy(a=1)"

        def _sections(self):
            return [("config", "a=1"), ("tree", "root{__}child")]

    obj = Dummy()
    assert repr(obj) == "Dummy(a=1)"
    with repr_style("simple"):
        html = obj._repr_html_()
        # a view exposes its detail directly: sections are rendered, no hint
        assert "a=1" in html
        assert "root{__}child" in html
        assert "for details" not in html


def test_result_named_view_protocol_matches_dict() -> None:
    from pynbodyext.calculate.result.views import NamedView

    result = _result()
    assert isinstance(result.named, NamedView)
    named = result.named
    assert "m" in named
    assert named["m"].label == "MassSum"
    assert set(named.keys()) == {"p", "m", "t"}
    assert len(named) == 3
    assert named == {"p": result.named["p"], "m": result.named["m"], "t": result.named["t"]}
    assert isinstance(result.named.get("m"), type(result.named["m"]))


def test_result_errors_warnings_protocol_matches_list() -> None:
    import numpy as np
    import pynbody

    from pynbodyext.calculate import ErrorPolicy, Pipeline, PropertyBase

    @PropertyBase.dataclass
    class AlwaysFails(PropertyBase[float]):
        def calculate(self, sim, params=None):
            raise RuntimeError("boom")

    @PropertyBase.dataclass
    class Good(PropertyBase[float]):
        def calculate(self, sim, params=None):
            return 1.0

    sim = pynbody.new(3)
    sim["x"] = np.arange(3.0)
    pipe = Pipeline({"ok": Good(), "bad": AlwaysFails()}, name="p")
    result = pipe.run(sim, errors=ErrorPolicy.COLLECT)
    assert bool(result.errors) is True
    assert len(result.errors) >= 1
    assert result.errors[0].message == "boom"
    assert isinstance(list(result.errors)[0].message, str)
    assert bool(result.warnings) is False


def test_named_view_summary_tracks_mutation() -> None:
    """NamedView must not cache a private copy that drifts from the dict.

    Regression guard: the view class used to keep a ``self._data`` copy while the
    dict/list protocol mutated in place, so repr/summary diverged from the real
    contents. Reading the live dict keeps them consistent.
    """
    result = _result()
    named = result.named
    before_keys = set(named.keys())
    named["zz"] = named[next(iter(named))]
    assert "zz" in named
    assert set(named.keys()) == before_keys | {"zz"}
    assert "zz" in named._summary()


def test_result_find_relations_and_constants() -> None:
    """``Result.find`` supports relation queries and string constants."""
    result = _result()
    root = result.root
    children = result.find("children", relative_to=root)
    assert {n.label for n in children} == {"MassSum", "TempMean"}

    prop = children[0]
    assert {n.label for n in result.find("parents", relative_to=prop)} == {"p"}
    assert {n.label for n in result.find("ancestors", relative_to=prop)} == {"p"}
    assert {n.label for n in result.find("descendants", relative_to=root)} == {"MassSum", "RBelow", "TempMean"}
    assert [n.node_id for n in result.find("root", relative_to=prop)] == [root.node_id]

    assert len(result.find("all")) == len(result.nodes)
    assert result.find("errors") == []


def test_calculator_base_options_overrides_run_options() -> None:
    """``options(**kwargs)`` overrides the calculator's default run options."""
    calc = make_pipeline()
    overridden = calc.options(cache=False, progress=False)
    assert overridden.default_options.cache is False
    assert overridden.default_options.progress is False
    # original calculator is unchanged (options returns a clone)
    assert calc.default_options.cache is True


def test_param_repr_is_readable() -> None:
    """``Param(...)`` must not leak dataclasses.Field internals in its repr."""
    from pynbodyext.calculate import Param

    text = repr(Param(default=0.0, field_name="pos"))
    assert text.startswith("Param(")
    assert "field_name='pos'" in text
    assert "mappingproxy" not in text
    assert "object at 0x" not in text


def test_calculator_base_signature_cache_and_clone_isolation() -> None:
    """``to_signature()`` is cached per instance, but clones get fresh signatures."""
    base = make_pipeline()
    s1 = base.to_signature()
    s2 = base.to_signature()
    assert s1 is s2, "to_signature() must reuse the memoised result"

    cloned = base.filter(RBelow(5.0))
    assert cloned.to_signature() is not s1, "cloned calculator must not reuse the base signature"
    assert cloned.signature_hash() != base.signature_hash()


def test_dependency_tree_and_summary_rows() -> None:
    from pynbodyext.calculate.display import TextReport

    calc = make_pipeline()
    tree = calc.dependency_tree
    assert isinstance(tree, TextReport)
    # still a plain str for every existing caller
    assert tree.strip().startswith("p<")
    assert isinstance(tree._repr_html_(), str)
    from pynbodyext.calculate import RecordPolicy

    scoped = MassSum().filter(RBelow(5.0)).record(RecordPolicy.SUMMARY)
    assert {row[0] for row in scoped._repr_summary_rows()} >= {"label", "record", "scope"}


def test_calculator_simple_card_names_the_dependency_tree() -> None:
    from pynbodyext.calculate.display import repr_style

    calc = make_pipeline()
    with repr_style("simple"):
        html = calc._repr_html_()
        assert ".dependency_tree" in html


def test_result_section_attributes_render_without_a_call() -> None:
    from pynbodyext.calculate.display import TextReport

    result = _result()
    for name in ("execution_tree", "performance", "cache"):
        report = getattr(result, name)
        assert isinstance(report, TextReport), name
        assert repr(report)
        assert isinstance(report._repr_html_(), str)


def test_result_simple_card_names_its_drilldown_attributes() -> None:
    """The simple card lists, as attributes, exactly the sections it does not inline."""
    from pynbodyext.calculate.display import repr_style

    result = _result()
    with repr_style("simple"):
        html = result._repr_html_()
    details = html.split("<strong>Details:</strong>")[1]
    for attr in ("named_values", "provenance", "execution_tree", "performance", "cache"):
        assert f"<code>.{attr}</code>" in details
    assert "()" not in details, "a drill-down is an attribute, never a call"


def test_simple_result_card_lists_details_without_building_them(monkeypatch) -> None:
    from pynbodyext.calculate.result.result import ErrorInfo

    result = _result()

    def unexpected(*args):
        raise AssertionError("a hidden drill-down was formatted")

    class UnformattedWarning:
        __str__ = unexpected

    result.warnings.append(UnformattedWarning())
    result.errors.append(ErrorInfo(error_type="ValueError", message="bad input"))
    for attr in ("named_values", "execution_tree", "performance", "cache"):
        monkeypatch.setattr(type(result), attr, property(unexpected))
    monkeypatch.setattr(type(result.provenance), "_display_rows", unexpected)
    monkeypatch.setattr(ResultRepr, "_result_error_rows", unexpected)

    html = result._repr_card().html("simple")
    for attr in ("named_values", "warnings", "errors", "provenance", "execution_tree", "performance", "cache"):
        assert f"<code>.{attr}</code>" in html


def test_simple_calculator_card_lists_its_tree_without_building_it(monkeypatch) -> None:
    pipeline = make_pipeline()

    def unexpected(self):
        raise AssertionError("a hidden dependency tree was formatted")

    monkeypatch.setattr(type(pipeline), "dependency_tree", property(unexpected))
    assert "<code>.dependency_tree</code>" in pipeline._repr_card().html("simple")


def test_provenance_shows_the_same_fields_in_every_style() -> None:
    """Regression: ``result.provenance`` used to dump its raw dataclass repr.

    The rich ``Result`` card folded provenance open with a clean table, while
    ``result.provenance`` itself printed every encoded signature payload.  Both
    must now show the same fields; only the markup differs.
    """
    from pynbodyext.calculate.display import html_escape, repr_style

    result = _result()
    provenance = result.provenance
    assert provenance is not None
    rows = provenance._display_rows()
    assert [label for label, _ in rows] == ["calculator hash", "sim signature", "wall time"]

    summary = repr(provenance)
    assert summary.startswith("Provenance(")
    assert "calculator hash" in summary
    assert "('dict'," not in summary  # no raw encoded payload

    with repr_style("rich"):
        card = result._repr_html_()

    for style in ("rich", "simple"):
        with repr_style(style):
            standalone = provenance._repr_html_()
        for label, value in rows:
            assert html_escape(label) in standalone
            assert html_escape(str(value)) in standalone
            assert html_escape(label) in card


def test_value_objects_self_render_instead_of_leaking_a_dataclass_repr() -> None:
    """Every user-facing value object renders; none prints a bare dataclass repr."""
    result = _result()
    node = result.get_named("m")
    summary = node.record.value_summary
    assert summary is not None

    for obj in (result.provenance, result.perf_summary, result.reports, result.diagnostics, result.observations, summary):
        text = repr(obj)
        assert text
        assert "object at 0x" not in text
        assert "('dict'," not in text
        html = obj._repr_html_()
        assert isinstance(html, str) and html


def test_error_info_is_renderable() -> None:
    from pynbodyext.calculate.result.result import ErrorInfo

    error = ErrorInfo(error_type="RuntimeError", message="boom", phase="calculate", traceback_text="Traceback ...")
    assert "boom" in repr(error)
    assert "phase='calculate'" in repr(error)
    html = error._repr_html_()
    assert "boom" in html
    assert "Traceback ..." in html


def test_text_report_is_a_str_that_renders() -> None:
    from pynbodyext.calculate.display import TextReport, repr_style

    report = TextReport("Node tree", "root\n└─ leaf")
    # str behaviour is preserved for every existing caller
    assert report == "root\n└─ leaf"
    assert report.splitlines() == ["root", "└─ leaf"]
    assert repr(report) == repr("root\n└─ leaf")

    for style in ("rich", "simple"):
        with repr_style(style):
            html = report._repr_html_()
            assert "Node tree" in html
            assert "leaf" in html


def test_run_options_text_and_html_list_the_same_fields() -> None:
    """A curated text repr must not hide rows the HTML table shows."""
    from pynbodyext.calculate import RunOptions
    from pynbodyext.calculate.display import html_escape

    options = RunOptions()
    text = repr(options)
    html = options._repr_html_()
    for name, label, _value in options._fields():
        assert f"{name}=" in text, f"RunOptions repr omits {name!r}"
        assert html_escape(label) in html


def test_result_card_reuses_the_section_attributes() -> None:
    """The rich card must render exactly what the section attributes return."""
    from pynbodyext.calculate.display import html_escape, repr_style

    result = _result()
    reports = (result.execution_tree, result.performance, result.cache)

    with repr_style("rich"):
        html = result._repr_html_()

    for report in reports:
        assert html_escape(str(report)) in html, f"{report.report_title!r} body differs from the card"


_CARD_TITLE_RE = re.compile(
    r"<summary>([^<]+)</summary>|<div class='pynbodyext-calc-section-title'>([^<]+)</div>"
)


def _card_titles(html: str) -> list[str]:
    """Section titles of a rendered card, in document order."""
    return [summary or section for summary, section in _CARD_TITLE_RE.findall(html)]


def _snake(title: str) -> str:
    return title.lower().replace(" ", "_")


def test_result_card_sections_are_nameable_attributes() -> None:
    """Every drill-down section of a card is an attribute of the same name.

    This is the contract behind the simple card: a section it does not inline is
    listed as ``.<attr>``, and that attribute must exist and show the section, so
    a reader of a notebook on GitHub can reach everything the rich card folds.
    """
    from pynbodyext.calculate.display import repr_style
    from pynbodyext.calculate.result.result import ErrorInfo

    result = _result()
    result.warnings.append("synthetic warning")
    result.errors.append(ErrorInfo(error_type="RuntimeError", message="synthetic error"))

    with repr_style("rich"):
        titles = _card_titles(result._repr_html_())
    assert titles == ["Named values", "Warnings", "Errors", "Provenance", "Execution tree", "Performance", "Cache"]

    card = result._repr_card()
    assert card.drilldown_attrs() == tuple(_snake(title) for title in titles)
    for attr in card.drilldown_attrs():
        assert hasattr(result, attr), f"section .{attr} has no attribute"

    with repr_style("simple"):
        html = result._repr_html_()
    for attr in card.drilldown_attrs():
        assert f"<code>.{attr}</code>" in html
    for title in titles:
        assert f"<h5>{title}</h5>" not in html, "a drill-down section is named, not inlined, in the simple card"


def test_calculator_card_sections() -> None:
    """Parameters and Signature are inlined everywhere; the tree is a drill-down."""
    from pynbodyext.calculate.display import repr_style
    from pynbodyext.filters import Sphere

    calc = Sphere("30 kpc")
    with repr_style("rich"):
        titles = _card_titles(calc._repr_html_())
    assert titles == ["Overview", "Parameters", "Signature", "Dependency tree"]

    card = calc._repr_card()
    assert card.drilldown_attrs() == ("dependency_tree",)
    assert hasattr(calc, "dependency_tree")

    with repr_style("simple"):
        html = calc._repr_html_()
    assert "<h5>Parameters</h5>" in html
    assert "<h5>Signature</h5>" in html
    assert "<code>.dependency_tree</code>" in html


def test_calculator_card_shows_parameters_and_signature() -> None:
    """The card spells out every parameter and the identity a result is stored under."""
    from pynbodyext.calculate.display import html_escape, repr_style
    from pynbodyext.filters import Sphere

    calc = Sphere("30 kpc")
    signature = calc.to_signature()
    for style in ("rich", "simple"):
        with repr_style(style):
            html = calc._repr_html_()
        assert html_escape('"30 kpc"') in html  # the given radius
        assert "(0, 0, 0)" in html  # the default centre ...
        assert "default" in html  # ... marked as a default
        assert signature.hash in html  # the full hash, not only the short one
        assert html_escape(signature.pretty()) in html
        assert "reconstructible" in html


def test_a_pipeline_card_has_no_parameter_section() -> None:
    """Only dataclass calculators have declared parameters to list."""
    from pynbodyext.calculate.display import repr_style

    with repr_style("rich"):
        titles = _card_titles(make_pipeline()._repr_html_())
    assert titles == ["Overview", "Signature", "Dependency tree"]


def test_compact_calculator_previews_distinguish_settings_without_expanding_defaults() -> None:
    from pynbodyext.calculate import Bin1D
    from pynbodyext.filters import FamilyFilter
    from pynbodyext.properties import ParamContain

    default = ParamContain().filter(FamilyFilter("star"))
    card = default._repr_card()
    assert all(section.collapsible and not section.open for section in card.sections())
    rich = card.html("rich")
    header, details = rich.split("<details", 1)
    assert "property" in header and "FamilyFilter" in header and "star" in header
    assert "legacy" not in header and "legacy" in details
    assert default.signature_hash() in details
    assert "inputs" not in header

    grid = Bin1D("r", nbins=25).with_active(["vz.mean@mass"])
    assert repr(grid) == 'Bin1D("r", nbins=25, active=("vz.mean@mass",))'
    rich = grid._repr_card().html("rich")
    header, details = rich.split("<details", 1)
    assert all(key in header for key in ("prop=", "nbins=25", "vz.mean@mass"))
    assert "include_rightmost" not in header and "include_rightmost" in details
    assert "<summary>Parameters</summary>" in rich
    assert " open><summary>" not in rich


def test_nested_transform_steps_in_scope_and_card_keep_repeats_and_recipe() -> None:
    from pynbodyext.calculate import Bin1D, TransformChain, TransformPlan
    from pynbodyext.calculate.display import html_escape
    from pynbodyext.transforms import ShiftPosTo, ShiftVelTo, WrapBox

    pair = TransformPlan(ShiftPosTo("ssc"), ShiftVelTo("com"), name="centre")
    chain = WrapBox().then(TransformChain(pair, pair, WrapBox().named("last <step>")))
    signature = chain.signature_text()
    tree = chain.dependency_tree
    order = "WrapBox -> ShiftPosTo -> ShiftVelTo -> ShiftPosTo -> ShiftVelTo -> last <step>"
    assert "steps=6" in repr(chain)
    assert dict(chain._repr_summary_rows())["steps"] == order
    scope = Bin1D("r", nbins=2).transform(chain).scope
    assert order in scope.short_label()
    for obj in (chain, scope):
        for style in ("rich", "simple"):
            html = obj._repr_card().html(style)
            assert html_escape(order) in html
            assert "<step>" not in html
    assert len(chain.transforms) == 2
    assert "centre" in tree and chain.dependency_tree == tree
    assert chain.signature_text() == signature


def test_scope_keeps_named_chains_and_transform_measurement_selection() -> None:
    from pynbodyext.filters import FamilyFilter
    from pynbodyext.transforms import ShiftPosTo, WrapBox

    shift = ShiftPosTo("ssc").filter(FamilyFilter("gas"))
    chain = WrapBox().then(shift).named("disk <frame>")
    scope = MassSum().transform(chain).scope
    assert "disk <frame> (WrapBox -> ShiftPosTo)" in scope.short_label()
    assert "gas" in shift._repr_card().html("rich").split("<details", 1)[0]


def test_operation_and_unreconstructible_signature_are_visible_when_closed() -> None:
    from pynbodyext.calculate import LambdaProperty

    op = MassSum() * 2
    assert "MassSum() * 2" in op._repr_card().html("rich").split("<details", 1)[0]
    opaque = LambdaProperty(lambda sim: 1)
    assert "not reconstructible" in opaque._repr_card().html("rich").split("<details", 1)[0]


def test_result_distinguishes_writing_a_version_from_reading_it() -> None:
    from pynbodyext.calculate import InMemoryResultStore
    from pynbodyext.properties import ParamSum

    options = {"store": InMemoryResultStore(), "sim_identity": lambda sim: ("sim", "fixture")}
    calc = ParamSum("mass")
    fresh = calc.run(make_sim(), **options)
    loaded = calc.run(make_sim(), **options)
    assert fresh.store_ref == loaded.store_ref and fresh.store_ref.version_id
    assert "from_store=True" in repr(loaded) and "from_store" not in repr(fresh)
    for style in ("rich", "simple"):
        assert fresh.store_ref.version_id in fresh._repr_card().html(style)
        assert "from store" not in fresh._repr_card().html(style)
        assert "from store" in loaded._repr_card().html(style)


def test_bin_edges_preview_is_bounded_without_losing_the_parameters() -> None:
    from pynbodyext.calculate import Bin1D

    plan = Bin1D("r", edges=list(range(2000)))
    assert len(repr(plan)) < 120 and "..." in repr(plan)
    header, details = plan._repr_card().html("rich").split("<details", 1)
    assert "1999" not in header and "1999" in details
    grid = Bin1D("r", nbins=2).run(make_sim())
    assert "shape=(2,)" in repr(grid) and "axes=r" in grid._repr_html_()


def test_rich_result_folds_success_but_opens_complete_errors() -> None:
    from pynbodyext.calculate.result.result import ErrorInfo

    result = _result()
    node = result.get_named("m")
    assert " open><summary>" not in result._repr_card().html("rich")
    assert " open><summary>" not in node._repr_card().html("rich")
    result.warnings.append("particle <cut>")
    for index in range(10):
        result.errors.append(ErrorInfo("ValueError", "x" * 70 + f" <bad {index}>", phase="calculate"))
    rich = result._repr_card().html("rich")
    assert " open><summary>Errors</summary>" in rich
    assert " open><summary>Execution tree</summary>" not in rich
    assert "particle &lt;cut&gt;" in rich
    assert "&lt;bad 9&gt;" in rich and "&lt;bad 9&gt;" in result.errors._repr_html_()
    assert "<bad 9>" not in rich


def test_array_previews_keep_units_and_shape_without_rendering_elements() -> None:
    import numpy as np
    from pynbody.array import SimArray

    from pynbodyext.calculate.result.views import NamedValuesView

    class NoRepr(SimArray):
        def __repr__(self):
            raise AssertionError("rendered all array elements")

    values = SimArray(np.arange(200.0), "Msol").view(NoRepr)
    result = _result()
    result.value = values
    result.root.record.value = values
    result.root.record.stored_value = True
    for obj in (result, result.root, NamedValuesView({"m": values})):
        for style in ("rich", "simple"):
            html = obj._repr_card().html(style)
            assert "Msol" in html and "(200,)" in html and "float64" in html
    assert "Msol" in repr(result) and "Msol" in repr(result.root)


def test_previews_do_not_materialize_indexed_particles_even_in_pipeline_outputs(monkeypatch) -> None:
    import numpy as np
    from pynbody.array import IndexedSimArray

    from pynbodyext.calculate.result.views import NamedValuesView

    sim = make_sim()
    sim["mass"].units = "Msol"
    selection = sim[np.array([4, 1])]["mass"]
    assert isinstance(selection, IndexedSimArray)
    calls = []

    def unexpected(*args, **kwargs):
        calls.append(1)
        raise AssertionError("preview requested a dense particle array")

    result = _result()
    monkeypatch.setattr(IndexedSimArray, "__array__", unexpected)
    result.value = result.root.record.value = selection
    result.root.record.stored_value = True
    values = NamedValuesView({"pipeline": {"mass": selection}})
    for obj in (result, result.root, values):
        assert "IndexedSimArray" in repr(obj)
        assert "Msol" in obj._repr_html_()
    assert not calls


def test_preview_handles_unavailable_units_and_overlong_small_arrays() -> None:
    import numpy as np
    from pynbody.array import SimArray

    class Detached(np.ndarray):
        @property
        def units(self):
            raise ValueError("detached")

    result = _result()
    result.value = np.arange(9).view(Detached)
    assert "units=unavailable" in repr(result)
    assert "units=unavailable" in result._repr_html_()
    result.root.record.value = SimArray(np.arange(6) * np.pi, "Msol")
    result.root.record.stored_value = True
    assert "Msol" in repr(result.root)


def test_long_info_and_named_views_keep_every_row_in_html() -> None:
    from pynbodyext.calculate.result.views import NamedValuesView

    values = NamedValuesView({f"mass{i}": i for i in range(80)})
    assert "+74 more" in repr(values)
    header, details = values._repr_card().html("rich").split("<details", 1)
    assert "mass0" in header and "mass79" not in header
    assert "mass79" in details and "mass79" in values._repr_card().html("simple")


def _emitted_card_classes(html: str) -> set[str]:
    """``pynbodyext-calc-*`` classes referenced by a rendered card."""
    classes = set()
    for attribute in re.findall(r"class='([^']*)'", html):
        classes.update(name for name in attribute.split() if name.startswith("pynbodyext-calc-"))
    return classes


def test_card_css_is_a_packaged_file_defining_every_emitted_class() -> None:
    """The stylesheet lives in ``display.css`` and covers the class contract.

    The rich helpers emit ``pynbodyext-calc-*`` class names and the stylesheet is
    the only place they are defined, so a renamed or missing class would silently
    render an unstyled card.  The CSS is package data (``display.css`` next to
    ``display.py``), hence the ``importlib.resources`` check: an unshipped file
    must fail here rather than only in someone's installed wheel.
    """
    import importlib.resources

    from pynbodyext.calculate import display

    css_file = importlib.resources.files("pynbodyext.calculate").joinpath("display.css")
    assert css_file.is_file(), "display.css is missing from the installed package"
    css = css_file.read_text(encoding="utf-8")
    assert ".pynbodyext-calc-card" in css
    assert display.HTML_STYLE == display.card_style()
    assert ".pynbodyext-calc-card" in display.HTML_STYLE

    result = _result()
    result.warnings.append("synthetic warning")
    node = result.get_named("m")
    rich_cards = [
        make_pipeline()._repr_html_(),
        result._repr_html_(),
        node._repr_html_(),
        result.provenance._repr_html_(),
        result.reports._repr_html_(),
    ]
    emitted = set().union(*(_emitted_card_classes(html) for html in rich_cards))
    assert emitted, "expected the rich cards to reference card classes"
    missing = sorted(name for name in emitted if f".{name}" not in css)
    assert not missing, f"class names emitted but not defined in display.css: {missing}"


def _scoped_contain():
    """``ParamContain().filter(...)`` — a property carrying a filter scope.

    A non-transform calculator takes its scope through ``ScopeSpec``, which the
    signature encodes as a ``{"node": "scoped", ...}`` wrapper.
    """
    from pynbodyext.filters import FamilyFilter, Sphere
    from pynbodyext.properties import ParamContain

    return ParamContain().filter(Sphere("30 kpc") & FamilyFilter("stars"))


def test_scoped_node_tree_label_is_not_a_raw_payload() -> None:
    """A scoped node labels with its base name; the scope shows as a child."""
    tree = _scoped_contain().dependency_tree
    assert "'node'" not in tree
    assert tree.strip().startswith('ParamContain(0.5, "r", "mass")<prop>')
    assert "└─ AndFilter<filt>" in tree


def test_scoped_node_pretty_is_not_a_raw_payload() -> None:
    """``pretty()`` is the human/store-facing key and must render, not dump a dict."""
    pretty = _scoped_contain().to_signature().pretty()
    assert "'node'" not in pretty
    assert pretty.startswith('ParamContain(0.5, "r", "mass").filter(')


def test_nested_scoped_argument_renders_compactly() -> None:
    """The reported case: a scoped property nested in another node's init args."""
    from pynbodyext.filters import FamilyFilter, Sphere
    from pynbodyext.transforms import ShiftVelTo

    node = ShiftVelTo().filter(Sphere(0.5 * _scoped_contain()) & FamilyFilter("stars"))
    tree = node.dependency_tree
    assert "'node'" not in tree
    assert 'Sphere(0.5 * ParamContain(0.5, "r", "mass"), (0, 0, 0))<filt>' in tree


def test_all_default_node_spells_out_its_defaults() -> None:
    """A node whose parameters are all defaults must describe itself.

    Otherwise it renders as a bare class name (``ParamContain``), which tells
    the reader nothing about what the node computes.
    """
    from pynbodyext.properties import ParamContain

    assert repr(ParamContain()) == 'ParamContain(0.5, "r", "mass")'
    assert ParamContain().to_signature().pretty() == 'ParamContain(0.5, "r", "mass")'


def test_label_lists_every_parameter_in_declaration_order() -> None:
    """A label is the full constructor call, defaults included.

    Hiding defaults made the label depend on which parameters happened to differ,
    so ``ShiftPosTo("ssc")`` listed everything while ``ShiftPosTo("com")`` listed
    only the mode.  One rule replaces it: every signature parameter, as the argument
    or the declared default.
    """
    from pynbodyext.filters import Sphere

    assert repr(Sphere("30 kpc")) == 'Sphere("30 kpc", (0, 0, 0))'
    assert Sphere("30 kpc").dependency_tree.strip() == 'Sphere("30 kpc", (0, 0, 0))<filt>'


def _scoped_chain():
    """The reported chain: transforms holding scope-filtered properties as args."""
    from pynbodyext.filters import FamilyFilter, Sphere
    from pynbodyext.properties import AngMomVec
    from pynbodyext.transforms import AlignVec, ShiftPosTo, ShiftVelTo, WrapBox

    re = _scoped_contain()
    return (
        WrapBox()
        .then(ShiftPosTo("ssc"))
        .then(ShiftVelTo().filter(Sphere(0.5 * re) & FamilyFilter("stars")))
        .then(AlignVec(AngMomVec().filter(Sphere(2 * re) & FamilyFilter("stars"))))
        .revert(False)
    )


def _walk(node, seen: set[int] | None = None):
    seen = set() if seen is None else seen
    if id(node) in seen:
        return
    seen.add(id(node))
    yield node
    for child in node.children():
        yield from _walk(child, seen)


def test_scoped_chain_renders_no_raw_payloads_anywhere() -> None:
    """No node in the graph may leak its encoded payload into a display string.

    This guards the whole class of bug reported for scoped properties: every
    signature payload node type needs a renderer in both printers, otherwise
    nested arguments and ``pretty()`` fall back to ``repr(dict)``.
    """
    chain = _scoped_chain()
    for node in _walk(chain):
        assert "'node'" not in node.dependency_tree, node.tree_label
        assert "'node'" not in node.to_signature().pretty(), node.tree_label


def test_both_printers_cover_every_payload_node_type() -> None:
    """Both printers must dispatch on every ``payload["node"]`` type.

    The scoped-property regression happened because a payload node type existed
    in the encoder with no renderer, so both printers silently fell back to
    ``repr(payload)``.  Keep the dispatch tables in sync with the node types the
    signature can carry.
    """
    from pynbodyext.calculate.nodes.serde import _SPECIAL_DECODERS
    from pynbodyext.calculate.result.render import SignaturePrinter, TreePrinter

    # All reconstructible types and the display-only lambda node.
    assert {"dataclass", "generic"} <= set(_SPECIAL_DECODERS)
    node_types = set(_SPECIAL_DECODERS) | {"lambda_property"}
    assert len(node_types) > 3
    assert node_types <= set(SignaturePrinter._CALCULATOR_HANDLERS)
    assert node_types <= set(TreePrinter._CALCULATOR_HEADERS)
