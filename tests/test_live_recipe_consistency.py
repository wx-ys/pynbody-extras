"""Execution must never reuse a different physical measurement after parameter drift."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.calculate import EvalEngine, InMemoryResultStore, Pipeline, PropertyBase, RunOptions
from pynbodyext.calculate.nodes.expr import ConstantProperty, LambdaProperty
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum, RadialTransport


@PropertyBase.dataclass
class WeightedTotal(PropertyBase):
    weights: object

    def calculate(self, sim, params=None):
        return np.dot(sim["mass"], self.weights)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("container", [list, np.array])
def test_mutating_a_shared_input_cannot_alias_another_branch(reverse, container):
    s = pynbody.new(star=2)
    s["mass"][:] = [2.0, 7.0]
    values = container([0.0, 1.0])
    changed = WeightedTotal(values)
    assert changed(s) == 7.0
    values[0] = 1.0
    outputs = {"changed": changed, "original": WeightedTotal(container([0.0, 1.0]))}
    job = Pipeline(dict(reversed(outputs.items())) if reverse else outputs)
    with pytest.raises(ValueError, match="changed.*new calculator"):
        job(s)


@pytest.mark.parametrize("mode", ["refresh", "auto", "manual"])
def test_database_validates_before_reuse_and_before_writing(mode, tmp_path):
    s = write_snapshot(tmp_path / "snap")
    calc = ParamSum("mass")
    with Database(tmp_path / "db") as db:
        original = calc.run(s, database=db)
        calc.parameter = "x"
        with pytest.raises(ValueError, match="changed"):
            calc.run(s, database=db, mode=mode)
        saved = ParamSum("mass").run(s, database=db)
        assert saved.from_store and saved.store_ref == original.store_ref
        assert float(saved.value.in_units("Msol")) == 10.0


def test_nested_filter_is_checked_before_an_engine_store_hit():
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[1.0, 0.0, 0.0], [4.0, 0.0, 0.0]], "kpc")
    sim["mass"] = SimArray([3.0, 8.0], "Msol")
    sphere = Sphere("2 kpc")
    job = Pipeline({"mass": ParamSum("mass").filter(sphere)})
    store = InMemoryResultStore()
    engine = EvalEngine()
    assert float(engine.run(job, sim, store=store).value["mass"]) == 3
    sphere.radius = "6 kpc"
    with pytest.raises(ValueError, match="changed"):
        engine.run(job, sim, store=store)
    with pytest.raises(ValueError, match="changed"):
        engine.run_light(job, sim, RunOptions())


def test_mutation_before_first_run_and_during_batch():
    s = pynbody.new(star=1)
    c = ParamSum("mass")
    c.parameter = "x"
    with pytest.raises(ValueError, match="changed"):
        c.run(s, cache=False)
    c = ParamSum("mass")
    with c.batch() as run_one:
        run_one(s)
        c.parameter = "x"
        with pytest.raises(ValueError, match="changed"):
            run_one(s)


def test_mutable_expression_literal_cannot_reuse_the_previous_result():
    sim = pynbody.new(star=1)
    weights = np.array([2.0, 5.0])
    scale = ConstantProperty(weights)
    # Use a live operand so constant folding cannot detach the supplied array.
    sim["mass"][:] = 2
    plan = Pipeline({"scaled": scale * ParamSum("mass")})
    store = InMemoryResultStore()
    np.testing.assert_array_equal(plan.run(sim, store=store).value["scaled"], [4.0, 10.0])
    weights[0] = 4.0
    with pytest.raises(ValueError, match="changed"):
        plan.run(sim, store=store)
    with pytest.raises(ValueError, match="changed"):
        Pipeline({"nested": scale})(sim)


def test_signing_only_the_root_protects_an_unexecuted_literal_before_first_store_hit():
    sim = pynbody.new(star=1)
    sim["mass"][:] = 2
    weights = np.array([2.0, 5.0])

    def make_plan(values):
        return Pipeline({"scaled": ConstantProperty(values) * ParamSum("mass")})

    store = InMemoryResultStore()
    make_plan(weights.copy()).run(sim, store=store)
    fresh = make_plan(weights)
    fresh.to_signature()
    weights[0] = 4.0
    with pytest.raises(ValueError, match="changed"):
        fresh.run(sim, store=store)


def test_session_only_branch_does_not_hide_drift_in_a_signed_sibling():
    sim = pynbody.new(star=1)
    weights = np.array([2.0, 5.0])
    local = LambdaProperty(len)
    job = Pipeline({"local": local, "literal": ConstantProperty(weights)})
    assert not job.to_signature().stable
    job._validate_recipe()
    weights[0] = 4
    with pytest.raises(ValueError, match="changed"):
        job(sim)
    assert Pipeline({"local": local})(sim) == {"local": 1}


@pytest.mark.parametrize("change", ["operator", "operand"])
def test_expression_structure_cannot_drift_after_signing(change):
    sim = pynbody.new(star=1)
    sim["mass"][:] = 2
    store = InMemoryResultStore()
    job = ParamSum("mass") + 3
    assert job.run(sim, store=store).value == 5
    if change == "operator":
        job.op_name = "mul"
    else:
        job.operands[1] = ConstantProperty(4)
    with pytest.raises(ValueError, match="changed"):
        job.run(sim, store=store)


def test_validating_signed_shared_subexpressions_visits_the_hook_once():
    calls = []

    class Factor(PropertyBase):
        def __init__(self):
            super().__init__()
            self.factor = 2

        def signature_payload(self):
            calls.append(1)
            return {"factor": self.factor}

        def calculate(self, sim, params=None):
            return self.factor

    factor = Factor()
    child = factor * ParamSum("mass")
    job = Pipeline({str(i): child for i in range(32)})
    signature = job.to_signature()
    assert len(calls) == 1
    assert len(signature.non_constructible_paths) == 32
    for i, path in enumerate(signature.non_constructible_paths):
        assert f"outputs['{i}']" in path
    calls.clear()
    job._validate_recipe()
    assert len(calls) == 1
    factor.factor = 4
    with pytest.raises(ValueError, match="changed"):
        job._validate_recipe()


@pytest.mark.parametrize("reverse", [False, True])
def test_transport_branches_preserve_their_own_boundaries(reverse):
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[1.5, 0.0, 0.0]], "kpc")
    sim["vel"] = SimArray([[1.0, 0.0, 0.0]], "kpc Gyr^-1")
    sim["mass"] = SimArray([1.0], "Msol")
    bounds = [0.0, 1.0, 3.0]
    a = RadialTransport(bounds)
    a(sim)
    bounds[1] = 2.0
    b = RadialTransport(bounds)
    jobs = {"b": b, "a": a} if reverse else {"a": a, "b": b}
    result = Pipeline(jobs)(sim)
    for key, expected in (("a", [0.0, 0.5]), ("b", [0.5, 0.0])):
        np.testing.assert_allclose(result[key]["mass_flux"].in_units("Msol Gyr^-1")[:, 0], expected)
