"""Check native frame contents, active handles and the next independent measurement."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.transformation import GenericTranslation, Rotation

from pynbodyext.calculate import Pipeline, PropertyBase
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import AlignVec, ShiftPosTo, ShiftVelTo


def particles():
    sim = pynbody.new(dm=2, star=2)
    for key, unit in (("pos", "kpc"), ("vel", "km s^-1")):
        del sim[key]
        sim[key] = SimArray(np.zeros((4, 3)), unit, dtype="f4")
        sim[key][:, 0] = [0.001, 0.002, 0.004, 74000.0]
    sim["mass"] = SimArray([1, 2, 4, 8], "Msol")
    return sim


@PropertyBase.dataclass
class Fail(PropertyBase):
    def calculate(self, sim, params=None):
        raise RuntimeError("measurement failed")


@pytest.mark.parametrize("errors", ["success", "raise", "collect_partial"])
@pytest.mark.parametrize("cache", [False, True])
def test_large_temporary_shift_preserves_aperture_membership(errors, cache):
    sim = particles()
    original = sim["pos"].copy()
    mass = ParamSum("mass").filter(Sphere("0.0015 kpc"))
    probe = ParamSum("x") if errors == "success" else Fail()
    shift = ShiftPosTo(np.array([74000.0, 0.0, 0.0]))
    measure = Pipeline({"before": mass, "during": probe.transform(shift), "after": mass})
    if errors == "raise":
        with pytest.raises(RuntimeError, match="measurement failed"):
            measure.run(sim, cache=cache)
    else:
        result = measure.run(sim, errors="raise" if errors == "success" else errors, cache=cache)
        assert result.ok == (errors == "success")
        assert result.value["before"] == result.value["after"] == 1
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["pos"], original)
    assert mass(sim) == 1


@pytest.mark.parametrize("field, transform", [("pos", ShiftPosTo), ("vel", ShiftVelTo)])
def test_restore_only_rows_in_the_view(field, transform):
    sim = particles()
    original = sim[field].copy()
    view = sim[[1, 2]]
    shift = transform(np.array([74000.0, 0.0, 0.0]), move_all=False)
    result = Pipeline({"during": ParamSum("x" if field == "pos" else "vx").transform(shift)}).run(view)
    assert result.value["during"] < -100000
    np.testing.assert_array_equal(sim[field], original)
    assert view.current_transformation() is None


@pytest.mark.parametrize("family", [False, True])
@pytest.mark.parametrize("pipeline", [False, True])
def test_readonly_field_rejects_rotation_before_mutating_the_outer_frame(family, pipeline):
    sim = particles()
    sim.dm["vector"] = np.ones((2, 3))
    outer = sim.translate([2.0, 0.0, 0.0])
    before = sim["pos"].copy(), sim["vel"].copy(), sim.dm["vector"].copy()
    field = sim.dm["vector"] if family else sim["vel"]
    field.flags.writeable = False
    rotation = AlignVec([-1.0, 0.0, 0.0])
    try:
        with pytest.raises(ValueError, match="read-only"):
            (Pipeline({"value": ParamSum("x").transform(rotation)}) if pipeline else rotation)(sim)
        assert sim.current_transformation() is outer
        for current, expected in zip((sim["pos"], sim["vel"], sim.dm["vector"]), before, strict=True):
            np.testing.assert_array_equal(current, expected)
    finally:
        field.flags.writeable = True
        outer.revert()


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_rotation_rolls_back_before_a_handle_is_available(monkeypatch, failure):
    sim = particles()
    sim.dm["vector"] = np.ones((2, 3))
    before = sim["pos"].copy(), sim["vel"].copy(), sim.dm["vector"].copy()
    apply = Rotation._apply_to_snapshot

    def fail_after_writes(self, target):
        apply(self, target)
        assert not np.array_equal(target["pos"], before[0])
        raise failure("after writes")

    monkeypatch.setattr(Rotation, "_apply_to_snapshot", fail_after_writes)
    with pytest.raises(failure, match="after writes"):
        AlignVec([-1.0, 0.0, 0.0])(sim)
    assert sim.current_transformation() is None
    for current, expected in zip((sim["pos"], sim["vel"], sim.dm["vector"]), before, strict=True):
        np.testing.assert_array_equal(current, expected)


def test_successful_standalone_shift_still_belongs_to_the_caller():
    sim = particles()
    handle = ShiftPosTo(np.array([1.0, 0.0, 0.0]))(sim)
    assert type(handle) is GenericTranslation
    assert sim.current_transformation() is handle
    sim["x"][1] = 3.0
    handle.revert()
    assert sim["x"][1] == 4.0
    assert sim.current_transformation() is None


def test_compound_handle_failure_restores_the_first_entry():
    sim = particles()
    original = sim["pos"].copy()
    shift = ShiftPosTo(np.array([74000.0, 0.0, 0.0]))
    chain = shift.then(shift).then(AlignVec([0.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="zero"):
        chain(sim)
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["pos"], original)


def test_registration_failure_after_writes_preserves_external_handle(monkeypatch):
    sim = particles()
    outer = sim.translate([1.0, 0.0, 0.0])
    original = sim["pos"].copy()
    register = sim._register_transformation

    def fail_after_registration(handle):
        register(handle)
        raise RuntimeError("registration failed")

    monkeypatch.setattr(sim, "_register_transformation", fail_after_registration)
    with pytest.raises(RuntimeError, match="registration failed"):
        ShiftPosTo(np.array([74000.0, 0.0, 0.0]))(sim)
    np.testing.assert_array_equal(sim["pos"], original)
    assert sim.current_transformation() is outer
    outer.revert()


def test_rotation_restores_loaded_vectors_and_inverts_later_fields():
    @PropertyBase.dataclass
    class AddVector(PropertyBase):
        def calculate(self, sim, params=None):
            sim["late"] = np.array(sim["pos"])
            return sim["late"].copy()

    sim = particles()
    sim.dm["vector"] = SimArray([[1, 4, 9], [1, 2, 5]], "km s^-1", dtype="f4")
    original = sim["pos"].copy(), sim["vel"].copy(), sim.dm["vector"].copy()
    rotated = AddVector().transform(AlignVec([1.0, 2.0, 3.0]))(sim)
    assert not np.array_equal(rotated, original[0])
    np.testing.assert_allclose(sim["late"], original[0], rtol=1e-6, atol=0.005)
    for current, expected in zip((sim["pos"], sim["vel"], sim.dm["vector"]), original, strict=True):
        np.testing.assert_array_equal(current, expected)


def test_measurement_field_edits_survive_native_reversal():
    @PropertyBase.dataclass
    class Edit(PropertyBase):
        def calculate(self, sim, params=None):
            sim["x"][0] = 3.0
            return sim["x"][0]

    sim = particles()
    Edit().transform(ShiftPosTo(np.array([1.0, 0.0, 0.0])))(sim)
    assert sim["x"][0] == 4.0


def test_inverse_failure_after_deregistration_restores_rows_and_stops_siblings(monkeypatch):
    sim = particles()
    original = sim["pos"].copy()

    def broken_inverse(self, target):
        target["x"][0] = 19
        raise RuntimeError("partial inverse")

    monkeypatch.setattr(GenericTranslation, "_unapply_to_snapshot", broken_inverse)
    shifted = ParamSum("x").transform(ShiftPosTo(np.array([74000.0, 0.0, 0.0])))
    result = Pipeline({"first": shifted, "later": ParamSum("x")}).run(sim, errors="collect_partial")
    assert not result.ok and result.value is None and "later" not in result.named
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(sim["pos"], original)


def test_explicit_unit_conversion_uses_the_native_inverse():
    @PropertyBase.dataclass
    class Convert(PropertyBase):
        def calculate(self, sim, params=None):
            sim["pos"].convert_units("pc")
            return sim["x"].copy()

    sim = particles()
    sim["x"] = [1, 2, 4, 8]
    value = Convert().transform(ShiftPosTo(SimArray([1.0, 0.0, 0.0], "kpc")))(sim)
    np.testing.assert_array_equal(value, [0, 1000, 3000, 7000])
    assert str(sim["pos"].units) == "pc"
    np.testing.assert_array_equal(sim["x"], [1000, 2000, 4000, 8000])
