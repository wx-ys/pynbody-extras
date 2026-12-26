"""Ordered expressions, declaration snapshots and lifetime-safe calculator identities."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline, PropertyBase, TransformBase, TransformChain
from pynbodyext.calculate.nodes.expr import ConstantProperty
from pynbodyext.calculate.result import _encoding
from pynbodyext.calculate.runtime import sim_identity
from pynbodyext.calculate.runtime.scopes import ScopeSpec
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter, Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


@pytest.fixture
def particles():
    sim = pynbody.new(star=1, gas=1)
    sim.star["mass"][:] = 2.0
    sim.gas["mass"][:] = 4.0
    sim["mass"].units = "Msol"
    return sim


@pytest.mark.parametrize("as_view", [False, True])
def test_address_recycling_cannot_reuse_other_particles(monkeypatch, as_view):
    # Force an address collision deterministically without changing Python's allocator.
    def address(value):
        # A still-live parent and its view necessarily have distinct addresses.
        return 42 if isinstance(value, pynbody.snapshot.SimSnap) and value is not snapshot else id(value)

    snapshot = pynbody.new(2)
    monkeypatch.setattr(sim_identity, "id", address, raising=False)
    monkeypatch.setattr(_encoding, "id", address, raising=False)
    snapshot["mass"][:] = [4, 9]
    store = InMemoryResultStore()
    mass = ParamSum("mass")
    for index, expected in enumerate((4, 9)):
        obj = snapshot[[index]] if as_view else pynbody.new(1)
        if not as_view:
            obj["mass"][:] = expected
        first = mass.run(obj, store=store)
        assert not first.from_store and float(first.value) == expected
        assert mass.run(obj, store=store).from_store
        del first, obj


@pytest.mark.parametrize("op", ["sum", "combine"])
def test_inner_selection_survives_composition_and_replay(particles, op):
    p, stars = ParamSum("mass"), FamilyFilter("star")
    if op == "sum":
        calc = (p + p).filter(stars) + p
        expected = 10
    else:
        calc = (p & p).filter(stars) & p
        expected = (2, 2, 6)
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        np.testing.assert_array_equal(recipe(particles), expected)


def test_same_operands_in_different_orders_are_distinct_calculations(particles):
    p = ParamSum("mass")
    a = p * 0 + 1e20 + (-1e20) + p
    b = p * 0 + 1e20 + p + (-1e20)
    assert a.signature_key != b.signature_key
    calc = Pipeline({"a": a, "b": b})
    for recipe in (calc, CalculatorBase.from_key(calc.signature_key)):
        got = recipe(particles)
        assert float(got["a"]) == 6
        assert float(got["b"]) == 0


def test_source_grouping_survives_floating_point_addition(particles):
    p = ParamSum("mass")
    assert float((p + (p * 0 + 1e20 + (-1e20)))(particles)) == 6


def test_zero_dimensional_constants_keep_units(particles):
    expr = ConstantProperty(SimArray(1.0, "kpc")) + ConstantProperty(SimArray(1.0, "pc"))
    assert float(expr(particles).in_units("pc")) == pytest.approx(1001)


@pytest.mark.parametrize("bound", [1.5, SimArray(1500.0, "pc")])
def test_clip_converts_bounds_and_promotes_before_assignment(particles, bound):
    values = ConstantProperty(SimArray([0, 2, 3], "kpc"))
    clipped = values.clip(vmin=bound)(particles)
    np.testing.assert_allclose(clipped.in_units("pc"), [1500, 2000, 3000])


def test_directly_assigning_scope_cannot_reuse_signed_value(particles):
    store, calc = InMemoryResultStore(), ParamSum("mass")
    assert float(calc.run(particles, store=store).value) == 6
    calc.scope = ScopeSpec(filter=FamilyFilter("star"))
    with pytest.raises(ValueError, match="changed"):
        calc.run(particles, store=store)


def test_only_an_individual_transform_can_select_measurement_particles():
    with pytest.raises(TypeError, match="individual"):
        TransformChain(ShiftPosTo("com")).measure_with(FamilyFilter("star"))


def test_cannot_broadcast_a_prefiltered_mask():
    with pytest.raises(TypeError, match="pre-filter"):
        Sphere(10).filter(FamilyFilter("gas"))


def test_subclass_is_neither_a_literal_nor_a_foldable_constant(particles):
    class Twice(ConstantProperty):
        def calculate(self, sim, params=None):
            return 2 * self._value

    custom = Twice(1)
    assert custom.to_signature().hash != ConstantProperty(1).to_signature().hash
    assert (custom + 1)(particles) == 3


@PropertyBase.dataclass(slots=True)
class NormalizedLabel(PropertyBase):
    label: str

    def __post_init__(self):
        self.label += "!"

    def calculate(self, sim, params=None):
        return self.label


def test_slots_capture_constructor_values_before_user_hooks(particles):
    calc = NormalizedLabel("stars")
    assert CalculatorBase.from_signature(calc.to_signature())(particles) == "stars!"


def test_transform_slots_preserve_target():
    @TransformBase.dataclass(slots=True)
    class Shift(TransformBase):
        def build_handle(self, sim, target, params=None):
            return target

    assert not Shift(move_all=False).move_all


def test_decorated_subclass_inherits_normalization_once(particles):
    @PropertyBase.dataclass
    class Child(NormalizedLabel):
        pass

    assert Child("stars")(particles) == "stars!"
