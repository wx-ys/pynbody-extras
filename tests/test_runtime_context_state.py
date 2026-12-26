"""ExecutionContext groups its mutable per-run state into cohesive sub-objects."""

from __future__ import annotations

from pynbodyext.calculate.runtime.context import ExecutionContext
from pynbodyext.calculate.runtime.options import RunOptions


def test_execution_context_substate_defaults() -> None:
    ctx = ExecutionContext(sim=None, sim_signature=(), run_id="r", options=RunOptions(), engine=None)
    assert ctx.nodes.registry == {}
    assert ctx.nodes.named == {}
    assert ctx.mutation.generation == 0
    assert ctx.mutation.field_generations == {}
    assert ctx.records.errors == []
    assert ctx.records.warnings == []
