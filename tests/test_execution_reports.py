"""Independent checks of expression rendering and per-run diagnostics."""

import copy
import pickle
import sys
import tracemalloc
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import PerfCollector, Pipeline, TraceCollector
from pynbodyext.calculate.display import TextReport, format_time
from pynbodyext.calculate.result.query import ResultQuery
from pynbodyext.calculate.result.reports import cache_section
from pynbodyext.calculate.result.repr import ResultRepr
from pynbodyext.calculate.runtime.progress import (
    LoggerProgressSink,
    NodeProgressEvent,
    RunProgressEvent,
    resolve_progress_sink,
)
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("timed", [True, False])
def test_phase_count_is_independent_of_timing(timed):
    result = ParamSum("mass").run(pynbody.new(1), perf_time=timed)
    assert result.perf_summary.phase_count == len(result.root.run.phases) > 0
    assert (result.perf_summary.total_time_s is not None) is timed


def test_nested_memory_phase_does_not_reset_or_stop_its_parent():
    timer = PerfCollector()
    started = tracemalloc.is_tracing()
    with timer.phase("outer", measure_memory=True) as outer:
        temp = bytearray(2000000)
        peak = tracemalloc.get_traced_memory()[1]
        del temp
        with timer.phase("inner", measure_memory=True):
            pass
        assert tracemalloc.is_tracing()
        assert tracemalloc.get_traced_memory()[1] >= peak
    assert tracemalloc.is_tracing() == started
    if not started:
        assert outer.memory_peak >= 2000000


def test_trace_expands_shared_nodes_in_order_and_rejects_cycles():
    nodes = {
        key: SimpleNamespace(node_id=key, label=key.upper(), children=children)
        for key, children in {"a": ["b", "c"], "b": ["c"], "c": []}.items()
    }
    trace = TraceCollector()
    assert trace.render_tree(nodes, "a").splitlines() == ["A [a]", "├─ B [b]", "│  └─ C [c]", "└─ C [c]"]
    nodes["c"].children.append("a")
    with pytest.raises(ValueError, match="cycle"):
        trace.render_tree(nodes, "a")


def test_trace_expands_deep_acyclic_trees():
    nodes = {
        str(i): SimpleNamespace(node_id=str(i), label="value", children=[str(i - 1)] if i else []) for i in range(1500)
    }
    lines = TraceCollector().render_tree(nodes, "1499").splitlines()
    assert len(lines) == 1500 and lines[-1].endswith("value [0]")


def test_report_copy_preserves_title_and_content():
    report = TextReport("heading", "payload")
    for copied in (copy.copy(report), copy.deepcopy(report), pickle.loads(pickle.dumps(report))):
        assert copied == "payload" and copied.report_title == "heading"


@pytest.mark.parametrize("seconds,expected", [(119.9, "2m 0s"), (3599.9, "1h 0m 0s"), (7199.9, "2h 0m 0s")])
def test_duration_rounding_carries_into_larger_units(seconds, expected):
    assert format_time(seconds) == expected


@pytest.mark.parametrize("radius,token", [(pynbody.units.Unit("kpc"), "kpc"), (np.float32(1), "1.0")])
def test_tree_renders_unit_and_numpy_arguments(radius, token):
    assert token in repr(Sphere(radius))


def test_print_unavailable_function():
    assert "unsupported" in Sphere(lambda sim: 0.5).to_signature().pretty()


def test_printed_operations_preserve_parentheses():
    a, b, c = map(ParamSum, ("mass", "x", "y"))
    x, y, z = [p.to_signature().pretty() for p in (a, b, c)]
    for op, expected in (
        (a / (b * c), f"{x} / ({y} * {z})"),
        (-(a + b), f"-({x} + {y})"),
        (a - (b - c), f"{x} - ({y} - {z})"),
        ((a**b) ** c, f"({x} ** {y}) ** {z}"),
        ((a + b).clip(1, 2), f"({x} + {y}).clip(1, 2)"),
    ):
        assert op.to_signature().pretty() == expected


@pytest.fixture
def shared():
    m = ParamSum("mass")
    return Pipeline({"a": m + 1, "b": m + 2}).run(pynbody.new(2))


def test_tree_can_hide_all_cache_markers(shared):
    assert "cache=hit" in ResultQuery.execution_tree(shared)
    assert "cache=" not in ResultQuery.execution_tree(shared, include_cache=False)


def test_cache_history_can_be_suppressed(shared):
    assert "Recent events" in cache_section(shared)
    assert "Recent events" not in cache_section(shared, max_events=0)
    with pytest.raises(ValueError):
        cache_section(shared, max_events=-1)


def test_single_failure_has_one_diagnostic_row():
    result = ParamSum("missing_example_field").run(pynbody.new(1), errors="collect")
    assert len(ResultRepr._result_error_rows(result)) == 1


@pytest.mark.parametrize("show", [True, False])
def test_progress_honors_indent_and_node_ids(show):
    logger = Mock()
    sink = LoggerProgressSink(indent="--", show_ids=show, log=logger)
    sink.on_node_start(NodeProgressEvent("id", "id:7", "mass", "property", depth=2))
    fmt, *args = logger.info.call_args.args
    msg = fmt % tuple(args)
    assert msg.count("--") == 2
    assert ("[n7]" in msg) is show


@pytest.mark.parametrize("mode", ["bar", "bar:phase", "bar-only"])
def test_no_duplicate_log_when_tqdm_unavailable(monkeypatch, mode):
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    event = RunProgressEvent("run", "measure")
    with patch.object(LoggerProgressSink, "on_run_start") as start:
        resolve_progress_sink(mode).on_run_start(event)
    start.assert_called_once_with(event)
