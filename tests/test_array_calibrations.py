"""Cosmological array parameters and stored values keep their own conversion conditions."""

import json

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, ConstantProperty, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore, ValueCodec
from pynbodyext.properties import ParamSum


def calibration(a, h):
    sim = pynbody.new(1)
    sim.properties.update(a=a, h=h)
    return sim


@pytest.mark.parametrize("order", [(0.5, 1.0), (1.0, 0.5)])
def test_same_constant_bytes_distinct_scales_in_pipeline_store_and_replay(order):
    target = calibration(0.25, 0.7)
    sources = [calibration(scale, 1.0) for scale in order]
    formulas = {str(i): ConstantProperty(SimArray([1.0, 2.0], "kpc a", sim=source)) for i, source in enumerate(sources)}
    expected = {str(i): np.array([1.0, 2.0]) * scale for i, scale in enumerate(order)}
    store = InMemoryResultStore()

    for name, formula in formulas.items():
        np.testing.assert_array_equal(formula(target).in_units("kpc"), expected[name])
    combined = Pipeline(formulas)(target)
    for name, formula in formulas.items():
        np.testing.assert_array_equal(combined[name].in_units("kpc"), expected[name])
        replay = CalculatorBase.from_key(formula.signature_key)
        assert replay.signature_key == formula.signature_key
        np.testing.assert_array_equal(replay(target).in_units("kpc"), expected[name])
        first = formula.run(target, store=store)
        hit = replay.run(target, store=store)
        fresh = replay.run(target, store=store, reuse=False)
        assert not first.from_store and hit.from_store and not fresh.from_store
        for result in (first, hit, fresh):
            np.testing.assert_array_equal(result.value.in_units("kpc"), expected[name])


def test_calibration_change_rejects_signed_parameter_even_for_hashed_arrays():
    source = calibration(0.5, 0.7)
    target = pynbody.new(1)
    array = SimArray(np.ones(200), "Msol h^-1", sim=source)
    formula = ConstantProperty(array)
    store = InMemoryResultStore()
    formula.run(target, store=store)
    source.properties["a"] = 1.0
    assert formula.run(target, store=store).from_store
    source.properties["h"] = 0.8
    with pytest.raises(ValueError, match="parameters have changed"):
        formula.run(target, store=store)
    assert not ConstantProperty(array).run(target, store=store).from_store


@pytest.mark.parametrize("unit", ["kpc", "Msol yr^-1"])
def test_physical_units_do_not_inherit_or_sign_unrelated_snapshot_properties(unit):
    sources = [calibration(0.5, 0.7), calibration(1.0, 0.8)]
    first, second = [SimArray([1.0], unit, sim=source) for source in sources]
    assert ConstantProperty(first).signature_key == ConstantProperty(second).signature_key
    codec = ValueCodec()
    payload = codec.encode(first)
    assert "conversion_context" not in payload
    assert payload == codec.encode(second)
    assert codec.decode(payload).conversion_context() == {}


def test_cached_mass_keeps_its_physical_conversion():
    target = calibration(0.5, 0.7)
    target["mass"][:] = 4.0
    target["mass"].units = "Msol h^-1"
    measurement = ParamSum("mass")
    store = InMemoryResultStore()
    first = measurement.run(target, store=store)
    hit = measurement.run(target, store=store)
    assert not first.from_store and hit.from_store
    for result in (first, hit):
        np.testing.assert_allclose(result.value.in_units("Msol"), 4.0 / 0.7)


def test_encoded_context_survives_detachment_views_and_portable_reencoding():
    source = calibration(0.25, 0.5)
    array = SimArray(np.ones(1024, dtype=np.float32), "kpc a**1/2 h^-1", sim=source)
    codec = ValueCodec(portable_only=True, compress_arrays=True)
    payload = json.loads(json.dumps(codec.encode(array)))
    source.properties["a"] = 1.0
    assert codec.content_hash(array) != codec.content_hash(codec.decode(payload))
    restored = codec.decode(payload)
    assert isinstance(restored, SimArray) and restored.sim is None
    assert restored.dtype == array.dtype and restored.units == array.units
    assert codec.encode(restored) == payload
    assert restored.conversion_context() == {"a": 0.25, "h": 0.5}
    np.testing.assert_allclose(restored[::2].copy().in_units("kpc"), 1.0)
    np.testing.assert_allclose(restored.in_units("kpc", h=1.0), 0.5)
    np.testing.assert_allclose(restored.in_units("kpc"), 1.0)


def test_absent_calibration_is_never_inferred_and_invalid_factors_are_rejected():
    codec = ValueCodec()
    payload = codec.encode(SimArray([1.0], "kpc a"))
    assert payload["conversion_context"] == {}
    assert codec.decode(payload).conversion_context() == {}
    for invalid in ({"a": -1.0}, {"a": np.nan}, {"a": True}, {"a": 0.0}, {"unknown": 1}):
        with pytest.raises(ValueError):
            codec.decode(dict(payload, conversion_context=invalid))
    with pytest.raises(ValueError, match="requires units"):
        codec.decode(dict(codec.encode(np.ones(2)), conversion_context={"a": 0.5}))


def test_legacy_cosmological_parameters_cannot_hit_new_context_free_keys():
    value = SimArray([1.0], "kpc a")
    formula = ConstantProperty(value)
    prefix, _, encoded = formula.signature_key.partition(":")
    legacy = json.loads(encoded)
    assert legacy["value"].pop("conversion_context") == {}
    with pytest.raises(ValueError, match="lacks a recorded conversion context"):
        CalculatorBase.from_key(prefix + ":" + json.dumps(legacy))
    assert CalculatorBase.from_key(formula.signature_key).signature_key == formula.signature_key

    codec = ValueCodec()
    payload = codec.encode(value)
    del payload["conversion_context"]
    with pytest.warns(RuntimeWarning, match="lacks a recorded conversion context"):
        restored = codec.decode(payload)
    assert restored.conversion_context() == {}
    np.testing.assert_array_equal(restored.in_units("kpc", a=0.25), [0.25])


def test_calibration_survives_masked_object_and_structured_storage():
    source = calibration(0.25, 0.5)
    codec = ValueCodec(portable_only=True)
    for dtype in (object, [("mass", "f8")]):
        array = SimArray(np.ones(3, dtype=dtype), "Msol h^-1", sim=source)
        payload = codec.encode(array)
        restored = codec.decode(payload)
        assert restored.conversion_context() == {"h": 0.5}
        assert codec.encode(restored) == payload
    masked = np.ma.array(SimArray([1.0, 2.0], "kpc a", sim=source), mask=[False, True])
    restored = codec.decode(codec.encode(masked))
    np.testing.assert_array_equal(restored.mask, masked.mask)
    np.testing.assert_array_equal(restored.data.in_units("kpc"), [0.25, 0.5])


def test_unlabelled_array_replays_without_inventing_a_unit_or_calibration():
    raw = SimArray([2.0])
    measurement = ConstantProperty(raw)
    restored = CalculatorBase.from_key(measurement.signature_key)
    assert restored.signature_key == measurement.signature_key
    value = restored(pynbody.new(dm=1))
    np.testing.assert_array_equal(value, raw)
    assert isinstance(value.units, type(raw.units))
    assert not value.conversion_context()
