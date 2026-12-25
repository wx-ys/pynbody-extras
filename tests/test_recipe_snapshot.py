"""A public recipe is a snapshot, including its selection and restoration policy."""

import json
import pickle

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorSignature, Pipeline, SampleTable, SignatureCatalog, calculator_from_signature
from pynbodyext.calculate.store.base import InMemoryResultStore
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def test_editing_export_cannot_redirect_a_live_signature():
    calc = ParamSum("mass")
    sig = calc.to_signature()
    key, digest = sig.cache_key(), sig.hash
    exported = sig.as_dict(full=True)
    imported = CalculatorSignature.from_dict(exported)
    exported["payload"]["init"]["parameter"] = "x"
    for saved in (sig, imported):
        assert saved.hash == digest and saved.cache_key() == key
        assert saved.payload["init"]["parameter"] == "mass"
        with pytest.raises(ValueError, match="recipe"):
            saved.payload["init"]["parameter"] = "x"
    assert calc.to_signature() is sig


def test_nested_lists_and_mappings_are_read_only_even_after_pickle():
    column = ParamSum("mass")
    sig = Pipeline({"a": column, "b": column}).to_signature()
    for saved in (sig, pickle.loads(pickle.dumps(sig))):
        with pytest.raises(ValueError, match="recipe"):
            saved.payload["outputs"].pop()
        with pytest.raises(ValueError, match="recipe"):
            saved.payload["outputs"][0].clear()
        data = saved.as_dict()
        assert data == json.loads(saved.to_json())
        data["payload"]["outputs"][0]["value"]["init"]["parameter"] = "x"
        assert data["payload"]["outputs"][1]["value"]["init"]["parameter"] == "mass"
        assert saved.hash == sig.hash


@pytest.mark.parametrize("before,after", [(None, 15), (3, 15), (3, None)])
def test_transform_aperture_participates_in_live_validation(before, after):
    node = ShiftPosTo("com")
    if before:
        node = node.measure_with(Sphere(f"{before} kpc"))
    original = node.to_signature()
    node.measure_filter = Sphere(f"{after} kpc") if after else None
    catalog = SignatureCatalog()
    with pytest.raises(ValueError, match="changed"):
        catalog.add(node)
    assert catalog.add(original) == original.hash


def test_transform_policy_participates_in_live_validation():
    node = ShiftPosTo("com")
    node.to_signature()
    node.revert_policy = next(p for p in type(node.revert_policy) if p != node.revert_policy)
    with pytest.raises(ValueError, match="changed"):
        node._validate_recipe()


def test_replay_decodes_signed_nodes_without_resigning_every_subtree(monkeypatch):
    signature = Pipeline({"mass": ParamSum("mass") + ParamSum("mass")}).to_signature()
    calls = []
    snapshot = CalculatorSignature.__post_init__

    def record(self):
        calls.append(self.payload["node"])
        snapshot(self)

    monkeypatch.setattr(CalculatorSignature, "__post_init__", record)
    replay = calculator_from_signature(signature)
    assert not calls
    assert signature.same_identity(replay.to_signature())


@pytest.mark.parametrize("reverse", [False, True])
def test_mass_export_cannot_redirect_a_warm_lookup_or_sample_column(reverse):
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[2.0, 0, 0], [16.0, 0, 0]], "kpc")
    sim["mass"] = SimArray([2.0, 8.0], "Msol")
    store = InMemoryResultStore()
    mass, x = ParamSum("mass"), ParamSum("x")
    x.run(sim, store=store)
    mass.to_signature().as_dict()["payload"]["init"]["parameter"] = "x"
    assert float(mass.run(sim, store=store).value.in_units("Msol")) == 10
    columns = [("mass", mass), ("x", x)]
    values = SampleTable(dict(reversed(columns) if reverse else columns)).add(sim).values
    assert float(values["mass"].in_units("Msol")) == 10
    assert float(values["x"].in_units("kpc")) == 18


def test_transform_changes_are_rejected_before_execution_and_on_batch_reuse():
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[2.0, 0, 0], [16.0, 0, 0]], "kpc")
    sim["mass"] = SimArray([2.0, 8.0], "Msol")
    node = ShiftPosTo("com").measure_with(Sphere("3 kpc"))
    history = node.to_signature()
    with node.batch() as run_one:
        node.measure_filter = Sphere("15 kpc")
        with pytest.raises(ValueError, match="changed"):
            run_one(sim)
        with pytest.raises(ValueError, match="changed"):
            node.run(sim)
    assert calculator_from_signature(history).measure_filter.radius == "3 kpc"
    np.testing.assert_array_equal(sim["x"], [2, 16])


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_filter_singleton_units_promote_before_conversion(shape):
    sim = pynbody.new(star=1)
    sim["mass"] = SimArray([1.0], "kg")
    value = SimArray(np.full(shape, 1e10, dtype=np.float32), "Msol")
    filt = Sphere("3 kpc")
    assert not hasattr(filt, "resolve_value_in_units")
    expected = filt._in_sim_units("1e10 Msol", "mass", sim)
    assert filt._in_sim_units(value, "mass", sim) == pytest.approx(expected)
