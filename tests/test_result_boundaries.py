"""Results expose one graph and one observation history across queries and reports."""

import sys
from dataclasses import replace
from itertools import pairwise
from typing import Any, get_type_hints

import pytest

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.calculate.diagnostics.observer import AccessObservation
from pynbodyext.calculate.diagnostics.perf import PhaseRecord
from pynbodyext.calculate.result import CycleError, render
from pynbodyext.calculate.result.query import ResultQuery
from pynbodyext.calculate.result.reports import perf_table
from pynbodyext.calculate.result.result import Result, ResultNode
from pynbodyext.calculate.result.signature import calculator_pretty_init_args
from pynbodyext.calculate.result.views import ObservationsView


@PropertyBase.dataclass
class LabelExample(PropertyBase[float]):
    factor: float = 2.0
    active: bool = Param.static(default=True, kw_only=True)

    def calculate(self, sim, params=None):
        return self.factor


def _graph(*names):
    nodes = {name: ResultNode(name, kind="property", signature=(), name=name) for name in names}
    return Result(None, root=nodes[names[0]], nodes=nodes, named={"first": nodes[names[0]]})


def test_query_type_hints_still_resolve_to_the_public_result_types():
    assert get_type_hints(ResultQuery.resolve_node) == {
        "result": Result[Any],
        "node": str | ResultNode,
        "return": ResultNode,
    }
    assert get_type_hints(ResultQuery.phases_of)["return"] == list[PhaseRecord]


def test_node_observation_fallback_works_in_lookup_and_reports():
    result = _graph("root", "child")
    node = result.root
    assert result.observations.all() == {}
    event = AccessObservation(node.node_id, "unique marker", reads={"mass"})
    node.run.observation = event
    assert result.observations.all() == {"root": event}
    for key in (node, "first", "root"):
        assert result.observations.of(key) is event
    assert result.observations.of("missing") is None
    assert result.observations.of("child") is None
    assert "unique marker" in result.report_observer(include_empty=True)
    indexed = AccessObservation("root", "indexed")
    result.observations["root"] = indexed
    assert result.observations.of(node) is indexed
    assert result.observations.all() == {"root": indexed}
    assert ObservationsView({"root": indexed}).of(node) is indexed


def test_copying_a_result_keeps_each_observation_view_bound_to_its_graph():
    result = _graph("root")
    result.root.run.observation = AccessObservation("root", "original")
    other = _graph("root")
    other.root.run.observation = AccessObservation("root", "updated")
    updated = replace(result, root=other.root, nodes=other.nodes)
    assert updated.observations.of("root") is other.root.run.observation
    assert result.observations.of("root") is result.root.run.observation


def test_path_walk_rejects_a_back_edge(monkeypatch):
    graph = _graph("root", "child")
    graph.root.children = ["child"]
    graph.nodes["child"].children = ["root"]
    children = ResultQuery.children_of
    visits = 0

    def bounded(result, node):
        nonlocal visits
        visits += 1
        assert visits <= 3, "cyclic results must not grow the traversal indefinitely"
        return children(result, node)

    monkeypatch.setattr(ResultQuery, "children_of", bounded)
    with pytest.raises(CycleError):
        ResultQuery.walk_depth_first(graph)


@pytest.mark.parametrize("report", [True, False])
def test_deep_results_do_not_depend_on_the_interpreter_recursion_limit(report):
    result = _graph(*map(str, range(sys.getrecursionlimit() + 5)))
    for parent, child in pairwise(result.nodes.values()):
        parent.children.append(child.node_id)
    if report:
        assert "1 node hidden" in perf_table(result, max_depth=len(result.nodes) - 2)
    else:
        assert ResultQuery.walk_depth_first(result) == list(result.nodes.values())


def test_shared_nodes_count_as_hidden_only_if_no_path_displays_them():
    graph = _graph("root", "long", "short", "middle", "shared", "last")
    graph.root.children = ["long", "short"]
    graph.nodes["long"].children = ["middle"]
    graph.nodes["middle"].children = ["shared"]
    graph.nodes["short"].children = ["shared"]
    graph.nodes["shared"].children = ["last"]
    assert [node.node_id for node in ResultQuery.walk_depth_first(graph)] == [
        "root",
        "long",
        "middle",
        "shared",
        "last",
        "short",
        "shared",
        "last",
    ]
    descendants = graph.find("descendants", relative_to="first")
    assert [node.node_id for node in descendants] == ["long", "middle", "shared", "last", "short"]
    assert [node.node_id for node in graph.find("ancestors", relative_to="last")] == [
        "shared",
        "short",
        "root",
        "middle",
        "long",
    ]
    assert "1 node hidden" in perf_table(graph, max_depth=2)
    assert "hidden" not in perf_table(graph, max_depth=3)


def test_live_constructor_label_can_use_a_local_plugin_declaration():
    @PropertyBase.dataclass
    class Local(LabelExample):
        pass

    assert calculator_pretty_init_args(Local(active=False)) == "2.0, active=False"


@pytest.mark.parametrize("live", [False, True])
def test_constructor_rendering_resolves_the_declaration_at_most_once(monkeypatch, live):
    calculator = LabelExample(active=False)
    signature = calculator.to_signature()
    calls = []
    resolve = render.resolve_signature_type

    def count(path):
        calls.append(path)
        return resolve(path)

    monkeypatch.setattr(render, "resolve_signature_type", count)
    text = calculator_pretty_init_args(calculator) if live else render.TreePrinter.dataclass_args(signature.payload)
    assert text == "2.0, active=False"
    assert len(calls) <= 1
