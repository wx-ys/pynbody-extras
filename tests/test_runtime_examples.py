"""Exercise notebook display and runtime documentation with a tiny local snapshot."""

import doctest
import inspect
import re

import pynbody
import pytest

from pynbodyext import calculate
from pynbodyext.calculate import display, runtime
from pynbodyext.calculate.runtime import sim_identity

APIS = {
    display: """
    Badge Card CardRenderer Code Fields InfoView Metrics Pre RichRenderer Section
    SimpleRenderer Table TextReport ViewObject card_style display_value get_repr_style
    mimebundle register_repr_style repr_style reset_repr_style subtree_nodes tree_lines
    validate_tree_limits
    """,
    calculate: """
    AccessEvent AccessObservation PerfCollector PerfSummary PhaseRecord TraceCollector TraceEvent
    CacheEvent ExecutionValue RuntimeCache ExecutionContext LogEvent resolve_value resolve_dynamic_value EvalEngine
    FilterResult NodeInput TransformResult ConfiguredSnapshotIdentity LogicalSnapshotIdentity
    RunOptions NullProgressSink ProgressSink CalcRuntime TransformRuntime Scope ScopeSpec
    id_based_sim_identity
    """,
    runtime: """
    CompositeProgressSink LoggerProgressSink NodeProgressEvent PhaseProgressEvent
    RunProgressEvent TqdmProgressSink bind_runtime
    """,
    sim_identity: "SimIdentityProvider snapshot_identity",
}


@pytest.mark.parametrize("obj", [getattr(m, n) for m, names in APIS.items() for n in names.split()])
def test_runtime_example(obj, monkeypatch):
    doc = inspect.cleandoc(obj.__doc__ or "")
    parts = re.split(r"^Examples\n--------\n", doc, flags=re.MULTILINE)
    assert len(parts) == 2 and "import " in parts[1] and "assert " in parts[1]
    monkeypatch.setattr(display, "_RENDERERS", display._RENDERERS.copy())
    monkeypatch.setattr(display, "_GLOBAL_STYLE", display._GLOBAL_STYLE.copy())
    sim = pynbody.new(star=2, gas=1)
    sim.star["mass"][:] = [2.0, 3.0]
    sim.gas["mass"][:] = [7.0]
    sim["mass"].units = "Msol"

    def check():
        inputs = {"sim": sim}
        if obj is calculate.resolve_dynamic_value:
            active = runtime.current_runtime()
            assert active is not None
            inputs.update(ctx=active.ctx, node_input=active.input)
        suite = doctest.DocTestParser().get_doctest(parts[1], inputs, obj.__name__, inspect.getfile(obj), 0)
        result = doctest.DocTestRunner().run(suite)
        assert result.failed == 0 and result.attempted == len(suite.examples) > 0

    if obj.__name__ in {
        "ExecutionContext",
        "LogEvent",
        "resolve_value",
        "resolve_dynamic_value",
        "CalcRuntime",
        "bind_runtime",
    }:

        @calculate.PropertyBase.dataclass
        class RuntimeExampleCheck(calculate.PropertyBase[int]):
            def calculate(self, sim, params=None):
                check()
                return len(sim)

        assert RuntimeExampleCheck()(sim) == len(sim)
    else:
        check()
