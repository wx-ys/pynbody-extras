"""Exercise lazy, family-specific fields through the installed Gadget HDF reader."""

from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pynbody
import pytest

import pynbodyext as pe
from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.filters import FamilyFilter, HighPass
from pynbodyext.properties import ParamSum


def write_gadget(path, *, many_dm=False):
    counts = np.array([4, 128 if many_dm else 2, 0, 0, 3, 0], dtype="u4")
    length, mass, velocity = 3.08567758e21, 1.98847e43, 1e5
    # Unit description, CGS factor and powers of a and h.
    scales = {
        "Coordinates": ("U_L", length, 1, -1),
        "Velocities": ("U_V", velocity, 0.5, 0),
        "Masses": ("U_M", mass, 0, -1),
        "Density": ("[U_M U_L^-3]", mass / length**3, -3, 2),
        "InternalEnergy": ("[U_V^2]", velocity**2, 0, 0),
    }
    with h5py.File(path, "w") as file:
        file.create_group("Header").attrs.update(
            NumPart_ThisFile=counts,
            NumPart_Total=counts,
            NumFilesPerSnapshot=1,
            MassTable=np.zeros(6),
            Time=0.5,
            Redshift=1.0,
            BoxSize=72.0,
            HubbleParam=0.7,
            Omega0=0.3,
            OmegaLambda=0.7,
        )
        file.create_group("Units").attrs.update(
            UnitLength_in_cm=length,
            UnitMass_in_g=mass,
            UnitVelocity_in_cm_per_s=velocity,
            UnitTime_in_s=length / velocity,
        )
        for kind in (0, 1, 4):
            group = file.create_group(f"PartType{kind}")
            ids = np.arange(int(counts[kind])) + 10 * kind + 1
            group["ParticleIDs"] = ids
            group["Masses"] = ids.astype(float)
            group["Coordinates"] = ids[:, None] + np.arange(3.0)
            group["Velocities"] = group["Coordinates"][()] / 4
            if kind == 1 and many_dm:
                # Give a mistaken whole-snapshot SPH lookup enough neighbours to silently succeed.
                group["ParticleIDs"][:] = np.arange(101, 101 + len(ids))
                group["Masses"][:] = 1
                group["Coordinates"][:] = np.random.default_rng(4).uniform(0, 20, (len(ids), 3))
                group["Velocities"][:] = 0
            if kind == 0:
                group["Density"] = 0.2 * ids
                group["InternalEnergy"] = 0.1 * ids
            if kind == 4:
                group["StellarFormationTime"] = 0.01 * ids
                group["Metallicity"] = 0.001 * ids
            for key, dataset in group.items():
                unit, factor, a, h = scales.get(key, ("dimensionless", 1.0, 0, 0))
                dataset.attrs.update(VarDescription=unit, CGSConversionFactor=factor)
                dataset.attrs["aexp-scale-exponent"] = a
                dataset.attrs["h-scale-exponent"] = h


def test_cached_gadget_preserves_lazy_family_fields_and_units(tmp_path):
    path = tmp_path / "snapshot_099.hdf5"
    write_gadget(path)
    native = pynbody.load(path)
    native.physical_units()
    fields = [
        ("gas", "rho"),
        ("gas", "u"),
        ("star", "metals"),
        ("star", "aform"),
        ("gas", "mass"),
        (None, "mass"),
        (None, "pos"),
        (None, "vel"),
    ]
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(native, simulation="box", snapshot="99")
        db.bind_loader("default", lambda uri: pynbody.load(Path(uri)))
        with db.particle_cache() as cache:
            for order in (fields, reversed(fields), fields):
                loaded = obj.load()
                assert loaded.filename == path and not loaded.partial_load
                for family, key in order:
                    expected = (getattr(native, family) if family else native)[key]
                    actual = (getattr(loaded, family) if family else loaded)[key]
                    assert actual.units == expected.units
                    np.testing.assert_allclose(actual, expected)
                loaded.gas["rho"][:] = -1
                loaded.star["metals"][:] = -1
                loaded["mass"][:] = -1
            assert (cache.hits, cache.misses) == (2, 1)


@pytest.fixture(params=[False, True], ids=["small", "many-dm"])
def mixed_snapshot(tmp_path, request):
    path = tmp_path / "snapshot_099.hdf5"
    write_gadget(path, many_dm=request.param)
    sim = pynbody.load(path)
    sim.physical_units()
    return sim


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("field", ["rho", "u", "mass"])
def test_filtered_gas_sum_matches_native_family(mixed_snapshot, tmp_path, cached, field):
    expected = mixed_snapshot.gas[field].sum()
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(mixed_snapshot, simulation="box", snapshot="99")
        with db.particle_cache() if cached else nullcontext():
            result = ParamSum(field).filter(FamilyFilter("gas")).run(obj, mode="manual")
        assert result.selection_observations.origins[0].indices == tuple(mixed_snapshot.gas.get_index_list(mixed_snapshot))
        assert result.value.units == expected.units
        np.testing.assert_allclose(result.value, expected)


def test_nested_family_filter_keeps_parent_order_and_duplicates(mixed_snapshot):
    sim = mixed_snapshot
    gas = sim.gas.get_index_list(sim)
    parent = sim[np.r_[gas[[3, 1, 1, 0]], sim.dm.get_index_list(sim)[:1]]]
    # Only gas particle IDs 4, 2, 2 survive both filters.
    calc = Pipeline({"energy": ParamSum("u").filter(FamilyFilter("gas"))}).filter(HighPass("iord", 1))
    result = calc.run(parent)
    assert result.selection_observations.origins[-1].indices == tuple(gas[[3, 1, 1]])
    expected = sim.gas["u"][[3, 1, 1]].sum()
    assert result.value["energy"].units == expected.units
    np.testing.assert_allclose(result.value["energy"], expected)


def test_family_filter_rejects_field_only_available_on_gas(mixed_snapshot):
    mixed_snapshot.gas["gas_tracer"] = np.arange(len(mixed_snapshot.gas))
    with pytest.raises(KeyError, match="gas_tracer"):
        ParamSum("gas_tracer").filter(FamilyFilter("star")).run(mixed_snapshot)


@pytest.mark.parametrize("intersect", [False, True])
def test_gadget3_mixed_subset_matches_independent_gas_view(snap, intersect):
    # Keep the reference load separate so it cannot prime the fields under test.
    native = pynbody.load(snap.filename)
    native.physical_units()
    snap.physical_units()
    gas_ids = np.arange(511, -1, -1)
    gas_ids[0] = gas_ids[1]
    indices = native.gas.get_index_list(native)[gas_ids]
    parent = snap[np.r_[indices, native.dm.get_index_list(native)[:512]]]
    selection = FamilyFilter("gas")
    if intersect:
        numbers = native.gas["iord"][gas_ids]
        threshold = float(np.median(numbers))
        keep = np.asarray(numbers) > threshold
        selection = HighPass("iord", threshold) & selection
        gas_ids, indices = gas_ids[keep], indices[keep]
    for field in ("u", "rho", "mass"):
        result = ParamSum(field).filter(selection).run(parent)
        expected = native.gas[field][gas_ids].sum()
        assert result.selection_observations.origins[0].indices == tuple(indices)
        assert result.value.units == expected.units
        np.testing.assert_allclose(result.value, expected, rtol=1e-6)


@pytest.mark.parametrize("family_first", [False, True])
def test_intersection_reads_native_gas_fields_without_changing_the_mask(mixed_snapshot, family_first):
    gas, keep = FamilyFilter("gas"), HighPass("iord", 1)
    joint = (gas & keep if family_first else keep & gas) & HighPass("iord", 2)
    mask = joint.run(mixed_snapshot).value
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(np.flatnonzero(mask), [2, 3])
    result = ParamSum("u").filter(joint).run(mixed_snapshot)
    assert result.selection_observations.origins[0].indices == (2, 3)
    np.testing.assert_allclose(result.value, mixed_snapshot.gas["u"][2:].sum())


def test_family_signature_separates_old_receipts_from_new_results(mixed_snapshot, tmp_path, monkeypatch):
    def recipe():
        return ParamSum("mass").filter(HighPass("iord", 1) & FamilyFilter("gas"))

    with pe.Database(tmp_path / "db") as db:
        obj = db.register(mixed_snapshot, simulation="box", snapshot="99")
        with monkeypatch.context() as prior:
            prior.setattr(FamilyFilter, "signature_version", 0)
            old_key = recipe().signature_key
            old = recipe().run(obj)
        current = recipe()
        assert current.signature_key != old_key
        with pytest.raises(ValueError, match="version"):
            CalculatorBase.from_key(old_key)
        fresh = CalculatorBase.from_key(current.signature_key).run(obj)
        assert not fresh.from_store
        assert current.run(obj).store_ref == fresh.store_ref != old.store_ref
    with pe.Database(tmp_path / "db", read_only=True) as db:
        with pytest.warns(UserWarning, match=r"FamilyFilter was recorded at signature_version 0"):
            saved = db.fetch(old.store_ref)
        np.testing.assert_array_equal(saved.value, old.value)
        np.testing.assert_array_equal(db.fetch(fresh.store_ref).value, fresh.value)


def test_filtered_density_pins_native_values_across_refresh_and_reopen(mixed_snapshot, tmp_path):
    expected = mixed_snapshot.gas["rho"].sum()
    calc = ParamSum("rho").filter(FamilyFilter("gas"))
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(mixed_snapshot, simulation="box", snapshot="99")
        with db.particle_cache() as cache:
            first = calc.run(obj)
            hit = calc.run(obj)
            refreshed = calc.run(obj, mode="refresh")
            assert (cache.misses, cache.hits) == (1, 1)
        assert not first.from_store and hit.from_store and not refreshed.from_store
        assert hit.store_ref == first.store_ref != refreshed.store_ref
    with pe.Database(tmp_path / "db") as db:
        refs = db.versions(first.store_ref)
        assert refs == [first.store_ref, refreshed.store_ref]
        for result in (first, hit, refreshed, *(db.fetch(ref) for ref in refs)):
            assert result.value.units == expected.units
            np.testing.assert_allclose(result.value, expected)


@pytest.mark.parametrize("mixed_snapshot", [True], indirect=True, ids=["many-dm"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("intersect", [False, True])
def test_shadowed_gas_density_cannot_enter_result_store(mixed_snapshot, tmp_path, cached, intersect):
    selection = FamilyFilter("gas")
    if intersect:
        selection = selection & HighPass("iord", 2)
    gas = ParamSum("rho").filter(selection)
    both = Pipeline({"all": ParamSum("rho"), "gas": gas})
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(mixed_snapshot, simulation="box", snapshot="99")
        with db.particle_cache() if cached else nullcontext():
            with pytest.raises(ValueError, match="rho.*gas"):
                both.run(obj, mode="auto")
            assert len(obj.results) == 0
            clean = gas.run(obj, mode="auto")
            assert not clean.from_store
        expected = mixed_snapshot.gas["rho"]
        np.testing.assert_allclose(clean.value, (expected[2:] if intersect else expected).sum())


@pytest.mark.parametrize("mixed_snapshot", [True], indirect=True, ids=["many-dm"])
def test_shadowed_field_is_checked_on_demand_without_changing_the_root(mixed_snapshot):
    sim = mixed_snapshot
    original = sim["rho"].copy()
    gas = FamilyFilter("gas")
    np.testing.assert_allclose(ParamSum("mass").filter(gas).run(sim).value, sim.gas["mass"].sum())
    with pytest.raises(ValueError, match="rho.*gas"):
        ParamSum("rho").filter(gas).run(sim)
    np.testing.assert_array_equal(sim["rho"], original)


@pytest.mark.parametrize("mixed_snapshot", [True], indirect=True, ids=["many-dm"])
@pytest.mark.parametrize("cached", [False, True])
def test_loader_with_shadowed_gas_density_cannot_hide_conflict(mixed_snapshot, tmp_path, cached):
    sim = mixed_snapshot
    original = sim["rho"].copy()
    gas = FamilyFilter("gas")
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="99")
        db.bind_loader("default", lambda uri: sim)
        with db.particle_cache() if cached else nullcontext():
            with pytest.raises(ValueError, match="rho.*gas"):
                ParamSum("rho").filter(gas).run(obj, mode="auto")
            assert len(obj.results) == 0
            mass = ParamSum("mass").filter(gas).run(obj, mode="auto")
            np.testing.assert_allclose(mass.value, sim.gas["mass"].sum())
    np.testing.assert_array_equal(sim["rho"], original)
