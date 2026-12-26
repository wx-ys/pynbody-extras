"""Regression tests for value-only batch execution."""

from __future__ import annotations

import pytest
from calculate_helpers import MassSum, make_pipeline, make_sim

from pynbodyext.calculate import ErrorPolicy, PropertyBase


def test_batch_returns_public_value_per_sim() -> None:
    """``batch`` yields a callable that returns the public value for each sim."""
    pipeline = make_pipeline()
    with pipeline.batch(cache=False) as run_one:
        first = run_one(make_sim())
        second = run_one(make_sim())
    assert first == {"m": 10.0, "t": 20.0}
    assert second == {"m": 10.0, "t": 20.0}


def test_batch_minimal_node_uses_run_minimal_path() -> None:
    """A node with no dependencies takes the ultra-minimal engine path."""
    calc = MassSum()
    with calc.batch(cache=False) as run_one:
        value = run_one(make_sim())
    assert value == 15.0


def test_batch_does_not_store_the_root_just_to_read_it_back(monkeypatch):
    from pynbodyext.calculate.runtime.context import ExecutionContext

    saved = []
    register = ExecutionContext.register_runtime_value

    def record(ctx, node_id, raw_value, public_value):
        saved.append(ctx.nodes.registry[node_id].name)
        register(ctx, node_id, raw_value, public_value)

    monkeypatch.setattr(ExecutionContext, "register_runtime_value", record)
    with make_pipeline("one_batch").batch() as run_one:
        assert run_one(make_sim()) == {"m": 10.0, "t": 20.0}
    assert saved and "one_batch" not in saved


def test_run_light_matches_run_value() -> None:
    """``EvalEngine.run_light`` and ``run`` agree on the public value."""
    from pynbodyext.calculate.runtime.engine import EvalEngine

    calc = MassSum()
    sim = make_sim()
    engine = EvalEngine()
    from pynbodyext.calculate.runtime.options import RunOptions

    light = engine.run_light(calc, sim, RunOptions(), _precomputed_node_sig=calc.signature())
    full = engine.run(calc, sim).value
    assert light == full == 15.0


@PropertyBase.dataclass
class AlwaysFails(PropertyBase[float]):
    def calculate(self, sim, params=None) -> float:
        raise RuntimeError("boom")


def test_batch_propagates_raise_error_policy() -> None:
    """A failing node under RAISE policy must raise through the batch caller."""
    sim = make_sim()

    with AlwaysFails().batch(cache=False, errors=ErrorPolicy.RAISE) as run_one:
        with pytest.raises(RuntimeError, match="boom"):
            run_one(sim)


def test_batch_collect_policy_returns_none_on_error() -> None:
    """Under a non-RAISE policy the batch caller swallows errors (returns None)."""
    sim = make_sim()

    with AlwaysFails().batch(cache=False, errors=ErrorPolicy.COLLECT) as run_one:
        assert run_one(sim) is None
