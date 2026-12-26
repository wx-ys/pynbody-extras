"""Scientific identity and valid publication across cache, replay and batch calls."""

import json

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import CalculatorBase, EvalEngine, Pipeline, PropertyBase, RunOptions
from pynbodyext.calculate.diagnostics.observer import observe_sim_access
from pynbodyext.calculate.nodes.expr import ConstantProperty
from pynbodyext.calculate.result.enums import CachePolicy, EffectPolicy, NodeStatus, RecordPolicy
from pynbodyext.calculate.runtime.context import ExecutionContext
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def test_masks_affect_replay_cache_and_live_recipe_validation():
    sim = pynbody.new(1)
    values = np.ma.array([1.0, 2.0], mask=[1, 0], hard_mask=True, fill_value=-10.0)
    first = ConstantProperty(values)
    second = ConstantProperty(np.ma.array(values.data, mask=[0, 1]))
    result = Pipeline({"a": first, "b": second})(sim)
    np.testing.assert_array_equal(result["b"].mask, [False, True])
    restored = CalculatorBase.from_key(first.signature_key)(sim)
    assert restored.hardmask and restored.fill_value == -10
    np.testing.assert_array_equal(restored.filled(), [-10, 2])
    values.mask[:] = False
    with pytest.raises(ValueError, match="changed"):
        first(sim)


@pytest.mark.parametrize("fill", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nonfinite_mask_fill_round_trips_through_recipe_key(fill, dtype):
    values = np.ma.array([1, 2], mask=[False, True], fill_value=fill, dtype=dtype)
    recipe = ConstantProperty(values)
    restored = CalculatorBase.from_key(recipe.signature_key)(pynbody.new(1))
    assert restored.dtype == values.dtype
    np.testing.assert_array_equal(restored.mask, values.mask)
    np.testing.assert_array_equal(restored.filled(), [1, fill])


def test_booleans_and_integral_weights_have_distinct_runtime_keys():
    values = Pipeline({"flag": ConstantProperty(True), "count": ConstantProperty(1)})(pynbody.new(1))
    assert type(values["count"]) is int
    store = InMemoryResultStore()
    value = ConstantProperty(True).run(pynbody.new(1), store=store)
    assert store.fetch(value.store_ref).value is True
    json.dumps(value.provenance.calculator_signature)


def test_enum_lives_through_json_and_is_not_its_value():
    constant = ConstantProperty(NodeStatus.OK)
    rebuilt = CalculatorBase.from_signature(constant.to_signature().to_json())
    assert rebuilt(pynbody.new(1)) is NodeStatus.OK
    assert constant.signature_key != ConstantProperty("ok").signature_key


@pytest.mark.parametrize(
    "literal",
    [
        np.complex64(1j),
        np.datetime64("2024-04-17"),
        np.datetime64("2024-04-17", "ns"),
        np.bytes_("foo"),
        np.str_("pair"),
        np.str_("pair\0"),
        np.float64(0.5),
        np.bytes_(b"foo\0"),
        np.longdouble(1),
        np.clongdouble(1 + 2j),
    ],
)
def test_numpy_literals_round_trip(literal):
    constant = ConstantProperty(literal)
    rebuilt = CalculatorBase.from_signature(constant.to_signature().to_json())
    value = rebuilt(pynbody.new(1))
    assert type(value) is type(literal) and value.dtype == literal.dtype and value == literal


def test_masked_array_with_opaque_content_retains_a_session_identity():
    opaque = object()
    calc = ConstantProperty(np.ma.array([opaque], mask=[False]))
    original = calc.to_signature().hash
    assert calc(pynbody.new(1))[0] is opaque
    assert calc.to_signature().hash == original


def test_distinct_nonportable_inputs_with_same_repr_do_not_alias():
    class Opaque:
        def __repr__(self):
            return "<unavailable>"

    a, b = Opaque(), Opaque()
    values = Pipeline({"a": ConstantProperty(a), "b": ConstantProperty(b)})(pynbody.new(1))
    assert values["a"] is a and values["b"] is b


@pytest.mark.parametrize("errors", ["raise", "collect"])
def test_leaf_transform_batch_returns_reversible_handle(errors):
    sim = pynbody.new(2)
    sim["pos"].units = "kpc"
    sim["x"][:] = [1, 2]
    with ShiftPosTo(np.array([1.0, 0.0, 0.0])).batch(errors=errors) as execute:
        handle = execute(sim)
    np.testing.assert_allclose(sim["x"], [0, 1])
    handle.revert()
    np.testing.assert_allclose(sim["x"], [1, 2])


class BadShape:
    @property
    def shape(self):
        raise ValueError("broken shape")


def test_cannot_save_a_pending_root_after_finalization_fails():
    @PropertyBase.dataclass
    class Measurement(PropertyBase):
        def calculate(self, sim, params=None):
            return BadShape()

    sim, store, calc = pynbody.new(1), InMemoryResultStore(), Measurement()
    result = calc.run(sim, errors="collect", store=store)
    assert not result.ok and result.root.status is NodeStatus.ERROR
    assert result.value is None and result.errors[0].message == "broken shape"
    assert result.store_ref is None and store.list_refs() == []


def test_record_failure_publishes_neither_cache_nor_runtime_value():
    @PropertyBase.dataclass
    class InvalidText(PropertyBase):
        def calculate(self, sim, params=None):
            return "\ud800"

    node = InvalidText()
    node.cache_policy = CachePolicy.FULL
    ctx = ExecutionContext(pynbody.new(1), (), "study", RunOptions(), EvalEngine())
    with pytest.raises(UnicodeEncodeError):
        ctx.public_value(node)
    assert not ctx.cache.store and not ctx.nodes.runtime


def test_failure_before_evaluation_preserves_the_original_exception(monkeypatch):
    register = ExecutionContext.register_node

    def interrupted(ctx, node):
        register(ctx, node)
        raise RuntimeError("registration interrupted")

    monkeypatch.setattr(ExecutionContext, "register_node", interrupted)
    with pytest.raises(RuntimeError, match="registration interrupted"):
        ParamSum("mass").run(pynbody.new(1), errors="collect")


def test_repeated_observation_keeps_tracking_hot_field_reads():
    sim = pynbody.new(2)

    def read_mass():
        return sim["mass"]

    # Keep the same subscription site hot across hook installation and removal.
    # CPython 3.13 can reuse an earlier __getitem__ after many class changes.
    for _ in range(600):
        for _ in range(24):
            read_mass()
        with observe_sim_access("mass", "mass") as observed:
            read_mass()
        assert [e.field for e in observed.events if e.operation == "read"] == ["mass"]


def test_observed_reads_cross_non_cached_children():
    sim = pynbody.new(2)
    sim["mass"][:] = 1
    ctx = ExecutionContext(sim, (), "study", RunOptions(observe=True), EvalEngine())
    x = ParamSum("mass")
    x.cache_policy = CachePolicy.NONE
    recipe = x + 1
    assert float(ctx.public_value(recipe)) == 3
    with observe_sim_access("edit", "edit"):
        sim["mass"][:] = 3
        ctx.advance_mutation_generation("mass edit")
    assert ctx.mutation.field_generations["mass"] == 1
    assert float(ctx.public_value(recipe)) == 7


def test_mutating_nodes_cannot_reuse_the_first_return_value():
    @PropertyBase.dataclass
    class Increment(PropertyBase):
        effect = EffectPolicy.MUTATING

        def calculate(self, sim, params=None):
            sim["mass"] += 1
            return float(sim["mass"].sum())

    sim = pynbody.new(2)
    sim["mass"][:] = 0
    inc = Increment()
    assert Pipeline({"first": inc, "second": inc})(sim) == {"first": 2, "second": 4}


def test_non_recording_sibling_cannot_hide_a_named_measurement():
    p = ParamSum("mass")
    result = Pipeline({"a": p.record(RecordPolicy.NONE), "b": p.keep("retained")}).run(pynbody.new(2))
    assert result.named["retained"] is result.named["b"]
    assert result.named["b"].record.stored_raw
    assert not result.named["a"].record.stored_raw


def test_no_auto_record_when_cache_disabled():
    result = Pipeline({"mass": ParamSum("mass")}).run(pynbody.new(2), cache=False)
    assert not result.named["mass"].record.stored_value


def test_debug_logging_in_value_only_batch():
    @PropertyBase.dataclass
    class Count(PropertyBase):
        def calculate(self, sim, params=None):
            self.debug("counting")
            return len(sim)

    with Count().batch() as execute:
        assert execute(pynbody.new(3)) == 3
