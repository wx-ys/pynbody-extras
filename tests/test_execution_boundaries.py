"""Graph-local reuse must preserve measurements, requested evidence and effects."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import InMemoryResultStore, NodeInput, Pipeline, PropertyBase
from pynbodyext.calculate.nodes.filters import FilterBase
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.result.enums import CachePolicy, EffectPolicy, RecordPolicy
from pynbodyext.calculate.result.exceptions import CycleError
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def particles(n=3):
    sim = pynbody.new(star=n)
    sim["mass"] = SimArray(np.arange(1.0, n + 1), "Msol")
    sim["pos"].units = "kpc"
    sim["x"][:] = np.arange(n) + 0.5
    return sim


def test_scoped_filter_evidence_follows_the_stored_operand_order():
    filt = (Sphere(3) & Sphere(1.5)).transform(ShiftPosTo(np.zeros(3)))
    result = ParamSum("mass").filter(filt).run(particles())
    (origin,) = result.selection_observations.origins
    base = filt.to_signature().payload["base"]
    radii = {p.path[0]: p.value for p in origin.parameters if p.path[-1] == "radius"}
    assert radii == {side: base[side]["init"]["radius"] for side in ("left", "right")}


def test_cycle_is_not_a_shared_diamond():
    @PropertyBase.dataclass
    class Loop(PropertyBase):
        def declared_dependencies(self):
            return [self]

        def calculate(self, sim, params=None):
            pytest.fail("declared cycle reached calculation")

    m = ParamSum("mass")
    assert (m + m)(particles()) == 12
    with pytest.raises(CycleError, match="(?i)cycl"):
        Loop().run(particles())


def test_retained_intermediates_and_record_policies_survive_sharing():
    m, sim = ParamSum("mass"), particles()
    for expr in ((m + m).keep("piece") + m, m + (m + m).keep("piece")):
        assert expr.run(sim).get("piece") == 12
    result = ((m & m).keep("pair") & m).run(sim)
    assert result.get("pair") == (6, 6) and result.value == (6, 6, 6)
    result = Pipeline({"a": m.keep("first") * 2, "b": m.keep("second") * 2}).run(sim)
    assert result.get("first") == result.get("second") == 6
    result = Pipeline({"a": m.record(RecordPolicy.NONE) * 2, "b": m.record(RecordPolicy.FULL) * 2}).run(sim)
    assert any(n.record.stored_raw for n in result.nodes.values() if n.record.policy == RecordPolicy.FULL)


@pytest.mark.parametrize("cache", [False, True])
def test_repeated_branch_names_never_return_an_unrelated_measurement(cache):
    sim = particles()
    m = ParamSum("mass").keep("inner")
    a = (m * 2).filter(Sphere(1))
    b = (m * 2).filter(Sphere(2))
    for graph in ({"a": a, "b": b}, {"b": b, "a": a}):
        out = Pipeline(graph).run(sim, cache=cache)
        assert out.value == {"a": 2, "b": 6}
        assert "inner" not in out.named
    out = Pipeline({"a": Pipeline({"m": a}), "b": Pipeline({"m": b})}).run(sim, cache=cache)
    assert out.value == {"a": {"m": 2}, "b": {"m": 6}}
    assert "m" not in out.named


@pytest.mark.parametrize("observe", [False, True])
def test_temporary_views_and_reused_mask_storage(observe):
    m = ParamSum("mass")

    @PropertyBase.dataclass
    class Rows(PropertyBase):
        def compute(self, runtime, params):
            sim = runtime.sim
            return sum(runtime.ctx.public_value(m, NodeInput(sim, sim[i : i + 1])) for i in range(len(sim)))

    assert Rows().run(particles(64), observe=observe).value == 2080
    scratch = np.zeros(3, dtype=bool)

    @FilterBase.dataclass
    class Row(FilterBase):
        index: int

        def build_mask(self, sim, params):
            scratch[:] = False
            scratch[self.index] = True
            return scratch

    graph = Pipeline({"a": (2 * m).filter(Row(0)), "b": (2 * m).filter(Row(1))})
    assert graph.run(particles(), observe=observe).value == {"a": 2, "b": 4}


@pytest.mark.parametrize("observe", [False, True])
def test_full_cache_cannot_suppress_writes_or_reuse_stale_reads(observe):
    @PropertyBase.dataclass
    class Increment(PropertyBase):
        effect = EffectPolicy.MUTATING
        cache_policy = CachePolicy.FULL

        def calculate(self, sim, params=None):
            sim["mass"] += 1
            return float(sim["mass"].sum())

    sim, m, step = particles(), ParamSum("mass"), Increment() + 1
    plan = Pipeline({"a": m, "b": step, "c": m, "d": step, "e": m})
    store = InMemoryResultStore()
    for offset in (0, 6):
        out = plan.run(sim, observe=observe, store=store)
        assert list(out.value.values()) == [v + offset for v in (6, 10, 9, 13, 12)]
        assert not out.from_store


def test_full_run_option_cannot_be_satisfied_by_a_stored_total():
    sim, store = particles(), InMemoryResultStore()
    total = ParamSum("mass") * 2
    total.run(sim, store=store)
    assert total.run(sim, store=store).from_store
    full = total.run(sim, store=store, default_record_policy=RecordPolicy.FULL)
    assert not full.from_store and len(full.nodes) > 1
    assert all(node.record.stored_raw for node in full.nodes.values())
    assert total.run(sim, store=store).from_store


def test_explicit_records_cannot_disappear_behind_a_stored_total():
    sim, store = particles(), InMemoryResultStore()
    m = ParamSum("mass")
    original = (m * 2).run(sim, store=store)
    assert (m * 2).run(sim, store=store).from_store
    child = (m.keep("piece") * 2).run(sim, store=store)
    assert not child.from_store and child.get("piece") == 6
    root = (m * 2).keep("total").run(sim, store=store)
    assert not root.from_store and root.get("total") == 12
    named = (m.named("sample") * 2).run(sim, store=store)
    assert not named.from_store and "sample" in named.named
    recorded = (m.record(RecordPolicy.FULL) * 2).run(sim, store=store)
    assert not recorded.from_store and any(node.record.stored_raw for node in recorded.nodes.values())
    assert store.fetch(original.store_ref).value == 12
    assert (m * 2).run(sim, store=store).from_store


def test_postprocessor_write_is_local_and_masked_output_keeps_units():
    @PropertyBase.dataclass
    class Mass(PropertyBase):
        def calculate(self, sim, params=None):
            return sim["mass"].copy()

    @PostprocessorBase.dataclass
    class Limit(PostprocessorBase):
        effect = EffectPolicy.MUTATING

        def process(self, value):
            value[value > 2] = 2
            return value

    m = Mass()
    out = Pipeline({"before": m, "after": Limit(source=m), "again": m})(particles())
    np.testing.assert_array_equal(out["before"], [1, 2, 3])
    np.testing.assert_array_equal(out["after"], [1, 2, 2])
    np.testing.assert_array_equal(out["again"], [1, 2, 3])

    @PropertyBase.dataclass
    class Masked(PropertyBase):
        def calculate(self, sim, params=None):
            a = np.ma.array(np.arange(3.0), mask=[True, False, False], hard_mask=True, fill_value=-1)
            a.units = units.Unit("kpc")
            return a

    value = Pipeline({"x": Masked()})(particles())["x"]
    assert value.units == units.Unit("kpc") and value.hardmask and value.fill_value == -1
    np.testing.assert_array_equal(value.mask, [True, False, False])


def test_partial_child_is_retried_and_changed_parameters_never_publish():
    calls = []

    @PropertyBase.dataclass
    class Retry(PropertyBase):
        def calculate(self, sim, params=None):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError("retry")
            return 9

    inner = Pipeline({"x": Retry()})
    result = Pipeline({"a": inner, "b": inner}).run(particles(), errors="collect_partial")
    assert result.errors and result.value == {"a": {"x": None}, "b": {"x": 9}}

    @PropertyBase.dataclass
    class Rewrite(PropertyBase):
        weights: np.ndarray

        def calculate(self, sim, params=None):
            self.weights[:] = 0.25
            return 1

    store = InMemoryResultStore()
    with pytest.raises(ValueError, match="parameters have changed"):
        Rewrite(np.ones(3)).run(particles(), store=store)
    assert not store.list_refs()
