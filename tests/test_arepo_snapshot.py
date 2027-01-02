"""Native lazy AREPO loading, scoped derivation, failure atomicity and replay."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody.snapshot.gadgethdf import ArepoHDFSnap, HDFArrayLoader
from test_arepo import BIG, _write

from pynbodyext import Database
from pynbodyext.calculate import snapshot_identity
from pynbodyext.database.particle_cache import isolated_root
from pynbodyext.filters import FamilyFilter, HighPass
from pynbodyext.properties import ParamSum, inspect_arepo, iter_arepo_particles
from pynbodyext.snapshots import load_arepo, with_gas_fields


def _material(path, index=0, parts=1, *, h=0.5, a=0.25):
    _write(path, index, parts)
    with h5py.File(path, "r+") as file:
        header = file["Header"].attrs
        header.update(Time=a, Redshift=1 / a - 1, HubbleParam=h)
        file.create_group("Config").attrs["VORONOI"] = 1
        counts = np.array([4, 1, 2, 2, 3, 1], dtype="u4")
        header.update(NumPart_Total=counts * parts, NumPart_ThisFile=counts)
        for i in (1, 2, 4, 5):
            n = counts[i]
            group = file.require_group(f"PartType{i}")
            if "ParticleIDs" in group:
                del group["ParticleIDs"]
            group["ParticleIDs"] = np.arange(n, dtype="u8") + np.uint64(100 * i + index * 10)
            if i != 1:
                group["Masses"] = np.full(n, i, dtype=float)
            group["Coordinates"] = np.full((n, 3), 10 * i + index, dtype=float)
            group["Velocities"] = np.full((n, 3), 4 * i, dtype=float)
        gas = file["PartType0"]
        gas["GFM_Metals"] = np.tile([0.75, 0.24, 0.01], (4, 1))
        gas["NeutralHydrogenAbundance"] = np.array([1.0, 0.25, 0.5, 0.0])
        gas["ElectronAbundance"] = np.arange(4) / 3
        gas.create_dataset("InternalEnergy", data=np.arange(1.0, 5.0), compression="gzip")
        gas["Temperature"] = np.full(4, 1.0e4)
        gas["GFM_Metallicity"] = np.full(4, 0.01)
        gas["Extra"].attrs.update(
            length_scaling=1, mass_scaling=0, velocity_scaling=0, a_scaling=1, h_scaling=-1, to_cgs=5
        )


@pytest.fixture
def shards(tmp_path):
    paths = [tmp_path / f"snap_099.{i}.hdf5" for i in range(2)]
    for i, path in enumerate(paths):
        _material(path, i, 2)
    return paths


def _ids():
    return np.array(
        [*(BIG + i for i in range(8)), 100, 110, 200, 201, 210, 211, 400, 401, 402, 410, 411, 412, 500, 510], dtype="u8"
    )


def test_dispatch_native_bulk_reads_only_on_access(shards, monkeypatch):
    assert pynbody.snapshot.identify(shards[0]) is ArepoHDFSnap
    seen = []
    load = HDFArrayLoader.load_arrays

    def read(self, families, sim, name, aliases):
        seen.append((name, [f.name for f in families]))
        return load(self, families, sim, name, aliases)

    monkeypatch.setattr(HDFArrayLoader, "load_arrays", read)
    s = load_arepo(shards[1])
    assert isinstance(s, ArepoHDFSnap) and not s.is_partially_loaded()
    assert pynbody.snapshot.identify(shards[0]) is ArepoHDFSnap
    assert len(s) == 22 and [len(s[f]) for f in s.families()] == [8, 6, 6, 2]
    assert not s.keys() and not s.family_keys() and not seen
    np.testing.assert_array_equal(s.gas["mNeutral"].in_units("Msol"), np.tile([1.5e10, 7.5e9, 2.25e10, 0], 2))
    assert sorted(seen) == sorted([(name, ["gas"]) for name in ("GFM_Metals", "mass", "NeutralHydrogenAbundance")])
    assert s.gas["mNeutral"][1] == 7.5e9 and len(seen) == 3
    np.testing.assert_array_equal(s["iord"], _ids())
    assert s["iord"].dtype == np.uint64
    np.testing.assert_array_equal(s.star["aform"], [-0.1, 0, 0.2] * 2)
    assert "TracerID" not in s.loadable_keys()
    np.testing.assert_allclose(s.gas["temp"].in_units("K"), 1e4)
    assert not s.gas.is_derived_array("temp")
    assert np.all(s.gas["temp_ideal"].in_units("K") != 1e4)
    np.testing.assert_allclose(s.gas["metals"], 0.01)
    np.testing.assert_allclose(s.gas["Extra"].in_units("cm"), 25)
    with pytest.raises(OSError, match="read-only"):
        s.write_array("mass")


@pytest.mark.parametrize("position", ["raw", "before", "after"])
@pytest.mark.parametrize("family_first", [True, False])
def test_lazy_physical_units_match_detached_chunks(shards, position, family_first):
    s = load_arepo(shards[0].parent)
    assert s.properties["a"] == 0.25 and s.properties["h"] == 0.5
    assert s.properties["boxsize"].in_units("kpc", **s.conversion_context()) == 10.0
    if position == "before":
        s.physical_units()
    if family_first:
        np.testing.assert_allclose(s.dm["mass"].in_units("Msol"), [1e10] * 2 + [4e10] * 4)
        assert s.gas["x"][0] == (9.5 if position == "before" else 19.0)
    if position == "after":
        s["vel"]
        s.gas["nH"]
        s.physical_units()
    fields = {"pos": "Coordinates", "vel": "Velocities", "iord": "ParticleIDs", "mass": "Masses"}
    for name, ptype, start, stop in [
        ("gas", 0, 0, 8),
        ("dm", 1, 8, 10),
        ("dm", 2, 10, 14),
        ("star", 4, 14, 20),
        ("bh", 5, 20, 22),
    ]:
        columns = (
            {**fields, "rho": "Density", "u": "InternalEnergy", "GFM_Metals": "GFM_Metals"} if ptype == 0 else fields
        )
        chunks = list(iter_arepo_particles(shards[0], family=ptype, fields=tuple(columns.values()), chunk_size=2))
        for key, raw in columns.items():
            expected = np.concatenate([np.asarray(chunk[raw]) for chunk in chunks])
            if key in fields:
                actual = s[key][start:stop]
            else:
                actual = s.gas[key]
            if key == "iord":
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual.in_units(chunks[0][raw].units), expected)
            assert actual.shape == expected.shape
        np.testing.assert_array_equal(getattr(s, name)["iord"], _ids()[8:14] if name == "dm" else _ids()[start:stop])
    np.testing.assert_array_equal(s["iord"], _ids())


@pytest.mark.parametrize("take", [np.array([0, 3, 4, 7, 8, 11, 12, 14, 19, 21]), slice(2, 22, 3), slice(0, 3)])
def test_pynbody_take_preserves_native_order_across_files_and_types(shards, take):
    s = load_arepo(shards[0].parent / "snap_099", take=take)
    assert s.partial_load and not s.keys()
    expected = _ids()[take]
    np.testing.assert_array_equal(s["iord"], expected)
    np.testing.assert_array_equal(s.gas["iord"], expected[expected >= BIG])
    full = load_arepo(shards[0])
    for name in ("pos", "mass", "vel"):
        np.testing.assert_array_equal(s[name], full[name][take])
    if len(s) == len(s.gas):
        np.testing.assert_array_equal(s["rho"], s.gas["rho"])
        np.testing.assert_array_equal(s["mNeutral"], s.gas["mNeutral"])


@pytest.mark.parametrize("fork", [False, True])
@pytest.mark.parametrize("gas_first", [False, True])
def test_mixed_root_cannot_obscure_stored_family_inputs(shards, fork, gas_first):
    root = load_arepo(shards[0])
    s = with_gas_fields(root) if fork else root
    if gas_first:
        cached = s.gas["nH"]
    for name in ("rho", "u", "nH", "mH", "mNeutral"):
        with pytest.raises(KeyError):
            s[name]
        assert name not in s.keys()
    np.testing.assert_allclose(s.gas["rho"].in_units("Msol kpc^-3"), 3.2e11)
    if gas_first:
        assert np.shares_memory(cached, s.gas["nH"])
    np.testing.assert_allclose(s.gas["mNeutral"].in_units("Msol"), np.tile([1.5e10, 7.5e9, 2.25e10, 0], 2))
    for f in (s.star, s.dm, s.bh):
        with pytest.raises(KeyError):
            f["mNeutral"]


@pytest.mark.parametrize("mode", ["missing", "shape", "dtype", "attribute", "alias", "mass", "unknown"])
def test_corrupt_late_shard_never_materializes_an_incomplete_column(shards, mode):
    key = "u"
    with h5py.File(shards[1], "r+") as file:
        gas = file["PartType0"]
        if mode in ("missing", "shape", "dtype"):
            del gas["InternalEnergy"]
            if mode == "shape":
                gas["InternalEnergy"] = np.zeros((4, 2))
            if mode == "dtype":
                gas["InternalEnergy"] = np.ones(4, dtype="f4")
        elif mode == "attribute":
            gas["InternalEnergy"].attrs["a_scaling"] = -1
        elif mode == "alias":
            gas["Velocity"] = gas["Velocities"]
            key = "vel"
        elif mode == "mass":
            file["PartType1/Mass"] = [10.0]
            key = "mass"
        elif mode == "unknown":
            gas["Extra"].attrs["h_scaling"] = 0
            key = "Extra"
    s = load_arepo(shards[0])
    target = s.dm if mode == "mass" else s.gas
    with pytest.raises(ValueError):
        target[key]
    assert key not in target.keys() and key not in s.keys()


def test_failed_disk_read_cannot_poison_the_cache(shards, monkeypatch):
    s = load_arepo(shards[0])
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            raise OSError("read failure")

        m.setattr(HDFArrayLoader, "load_arrays", fail)
        with pytest.raises(RuntimeError, match="rho"):
            s.gas["rho"]
        assert "rho" not in s.gas.keys()
    np.testing.assert_array_equal(s.gas["rho"], 2.0)


def test_independent_epochs_and_named_loader_replay(tmp_path):
    path = tmp_path / "snap.hdf5"
    _material(path)
    other = tmp_path / "other.hdf5"
    _material(other, h=1.0, a=1.0)
    first, second = map(load_arepo, [path, other])
    assert snapshot_identity(first)[0] == snapshot_identity(first.gas)[0] == "session"
    np.testing.assert_allclose(first.gas["nH"], 16 * second.gas["nH"])
    np.testing.assert_allclose(first.gas["mNeutral"], 2 * second.gas["mNeutral"])
    mass = ParamSum("mass").filter(FamilyFilter("gas"))
    for root, expected in [(first, 2e11), (second, 1e11)]:
        raw = mass(root)
        assert raw.units == root.gas["mass"].units
        assert raw.in_units("Msol", **root.conversion_context()) == pytest.approx(expected)
    calc = ParamSum("mNeutral").filter(FamilyFilter("gas") & HighPass("mass", "3e10 Msol"))
    with Database(tmp_path / "results.sqlite") as db:
        with pytest.raises(ValueError, match="stable"):
            db.register(first, simulation="box", snapshot="99")
        db.bind_loader("cosmo-v1", load_arepo)
        item = db.register(first, simulation="box", snapshot="99", loader="cosmo-v1")
        with db.particle_cache() as cache:
            result = calc.run(item)
            assert calc.run(item).from_store
            refreshed = calc.run(item, mode="refresh")
            assert (cache.misses, cache.hits) == (1, 1)
        assert result.store_ref != refreshed.store_ref
        assert refreshed.value.in_units("Msol") == pytest.approx(3.0e10)
    with Database(tmp_path / "results.sqlite") as db:
        for ref in db.versions(result.store_ref):
            np.testing.assert_allclose(db.fetch(ref).value.in_units("Msol"), 3.0e10)


@pytest.mark.data
def test_public_cosmological_and_noncomoving_snapshots(_test_data):
    directory = _test_data / "arepo"
    path = directory / "cosmobox_015.hdf5"
    s = load_arepo(path)
    assert [len(s.gas), len(s.dm), len(s.star)] == [262101, 262144, 55]
    assert not s.keys()
    np.testing.assert_array_equal(s.gas["iord"], pynbody.load(path).gas["iord"])
    raw = next(iter_arepo_particles(path, family="gas", fields=("Masses", "Density"), chunk_size=256))
    np.testing.assert_allclose(s.gas["mass"][:256].in_units("Msol"), raw["Masses"], rtol=2.0e-7)
    np.testing.assert_allclose(s.gas["rho"][:256].in_units("Msol kpc^-3"), raw["Density"], rtol=2.0e-7)
    np.testing.assert_allclose(
        s.gas["mHI"].in_units("Msol"), s.gas["mass"].in_units("Msol") * s.gas["HIMassFraction"], rtol=2.0e-7
    )
    with pytest.raises(ValueError, match="cosmological"):
        load_arepo(directory / "agora_100.hdf5")


@pytest.mark.parametrize("at", ["all", "gas_only", "last_family"])
def test_failed_vector_read_preserves_siblings_and_retries(shards, monkeypatch, at):
    s = load_arepo(shards[0], take=slice(0, 3) if at == "gas_only" else None)
    target = s
    if at == "gas_only":
        target = s.gas
    if at == "last_family":
        for f in (s.gas, s.dm, s.star):
            f["pos"]
        target = s.bh
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            raise OSError("read failure")

        m.setattr(HDFArrayLoader, "load_arrays", fail)
        with pytest.raises(RuntimeError, match="pos"):
            target["x"]
    assert not {"pos", "x", "y", "z"}.intersection(target.keys())
    if at == "last_family":
        assert "pos" in s.star.keys() and "pos" not in s.keys()
        np.testing.assert_allclose(s.gas["x"][0], 19.0)
    np.testing.assert_allclose(s["x"][0], 19.0)
    np.testing.assert_array_equal(s["pos"][:, 0], s["x"])


def test_header_mismatch_on_last_file(shards):
    with h5py.File(shards[-1], "r+") as f:
        f["Header"].attrs["ExpansionFactor"] = 1.0
    with pytest.raises(ValueError, match="ExpansionFactor"):
        load_arepo(shards[0])


def test_mixed_integer_width_never_narrows_unsigned_ids(shards):
    for path in shards:
        with h5py.File(path, "r+") as f:
            del f["PartType5/ParticleIDs"]
            f["PartType5/ParticleIDs"] = np.array([5], dtype="u4")
    for first in ["root", "gas", "bh"]:
        s = load_arepo(shards[0])
        if first == "gas":
            np.testing.assert_array_equal(s.gas["iord"], _ids()[:8])
        elif first == "bh":
            np.testing.assert_array_equal(s.bh["iord"], [5, 5])
        with pytest.raises(ValueError, match="schema"):
            s["iord"]
        assert "iord" not in s.keys()


@pytest.mark.parametrize("make_copy", [with_gas_fields, isolated_root])
@pytest.mark.parametrize("narrow_first", [False, True])
@pytest.mark.parametrize("selection", [False, True])
def test_copy_preserves_id_width_before_and_during_family_promotion(shards, make_copy, narrow_first, selection):
    for path in shards:
        with h5py.File(path, "r+") as file:
            del file["PartType5/ParticleIDs"]
            file["PartType5/ParticleIDs"] = np.array([5], dtype="u4")
    source = load_arepo(shards[0])
    target = make_copy(source[[0, 21]] if selection else source)
    assert target.is_partially_loaded() == selection
    if narrow_first:
        assert target.bh["iord"].dtype == np.uint32
    expected = _ids()[: 1 if selection else 8]
    np.testing.assert_array_equal(target.gas["iord"], expected, strict=True)
    assert target.bh["iord"][0] == 5
    np.testing.assert_array_equal(target.gas["iord"], expected, strict=True)
    if selection:
        np.testing.assert_array_equal(target["iord"], np.array([BIG, 5], dtype=np.uint64), strict=True)
    else:
        assert "iord" not in target.keys()
        assert target.bh["iord"].dtype == np.uint32
        with pytest.raises(ValueError, match="schema"):
            target["iord"]


@pytest.mark.parametrize("first", [0, 1])
def test_aliases_use_the_same_schema_and_conversion(shards, first):
    for path in shards[first:]:
        with h5py.File(path, "r+") as f:
            f.move("PartType0/Velocities", "PartType0/Velocity")
            f.move("PartType0/Masses", "PartType0/Mass")
            f.move("PartType4/GFM_StellarFormationTime", "PartType4/StellarFormationTime")
    s = load_arepo(shards[0])
    np.testing.assert_allclose(s.gas["vel"].in_units("km s^-1"), 4.0)
    np.testing.assert_allclose(s.gas["mass"].in_units("Msol"), np.tile([2.0e10, 4.0e10, 6.0e10, 8.0e10], 2))
    np.testing.assert_allclose(s.star["aform"], [-0.1, 0, 0.2] * 2)


@pytest.mark.parametrize("take", [[0, 0], [2, 1], [-1], [22], [2.3], [True], 1, [[1]], slice(None, None, -1)])
def test_native_take_validation(shards, take):
    with pytest.raises(ValueError, match="take"):
        load_arepo(shards[0], take=take)


@pytest.mark.parametrize("take", [[], slice(2, 2), np.array([], dtype=int)])
def test_empty_take_preserves_schema(shards, take):
    s = load_arepo(shards[0], take=take)
    assert len(s) == 0 and not s.keys()
    assert s["iord"].shape == (0,) and s["iord"].dtype == np.uint64
    assert s["pos"].in_units("kpc").shape == (0, 3)
    assert s.gas["rho"].in_units("Msol kpc^-3").shape == (0,)
    assert s.gas["mNeutral"].in_units("Msol").shape == (0,)


def test_reopen_checked_prefix_for_padded_h5_files(tmp_path):
    for i in range(2):
        _material(tmp_path / f"snapshot.{i:03}.h5", i, 2)
    s = load_arepo(tmp_path)
    np.testing.assert_array_equal(load_arepo(s.filename)["iord"], _ids())


def test_disk_species_override_recipe_and_retain_correct_family(shards):
    for path in shards:
        with h5py.File(path, "r+") as file:
            gas = file["PartType0"]
            gas["mH"] = np.array([1.0, 2.0, 3.0, 4.0])
            gas["mH"].attrs.update(
                length_scaling=0, mass_scaling=1, velocity_scaling=0, a_scaling=0, h_scaling=0, to_cgs=1.0e33
            )
    root = load_arepo(shards[0])
    for s in (root, with_gas_fields(root)):
        with pytest.raises(KeyError):
            s["mH"]
        np.testing.assert_allclose(s.gas["mH"].in_units("g"), np.tile([1.0e33, 2.0e33, 3.0e33, 4.0e33], 2))
        assert not s.gas.is_derived_array("mH")
        np.testing.assert_allclose(s.gas["mNeutral"].in_units("g"), np.tile([1.0e33, 0.5e33, 1.5e33, 0.0], 2))


def test_zero_counts_and_absent_first_group_do_not_shift_other_families(shards):
    for i, path in enumerate(shards):
        with h5py.File(path, "r+") as file:
            attrs = file["Header"].attrs
            total = attrs["NumPart_Total"]
            total[0] = 4
            attrs["NumPart_Total"] = total
            if not i:
                local = attrs["NumPart_ThisFile"]
                local[0] = 0
                attrs["NumPart_ThisFile"] = local
                del file["PartType0"]
    s = load_arepo(shards[0])
    np.testing.assert_array_equal(s["iord"], _ids()[4:])
    np.testing.assert_array_equal(s.gas["iord"], _ids()[4:8])
    np.testing.assert_allclose(s.gas["mNeutral"], [1.5e10, 7.5e9, 2.25e10, 0])


def test_empty_type_with_placeholder_ids_is_not_a_material_family(tmp_path):
    path = tmp_path / "empty.hdf5"
    _material(path)
    with h5py.File(path, "r+") as file:
        attrs = file["Header"].attrs
        count = attrs["NumPart_Total"]
        count[5] = 0
        attrs.update(NumPart_Total=count, NumPart_ThisFile=count)
        del file["PartType5"]
        file["PartType5/ParticleIDs"] = np.empty(0, dtype="u8")
    s = load_arepo(path)
    assert not len(s.bh) and "vel" in s.loadable_keys()
    np.testing.assert_array_equal(s["iord"], [BIG, BIG + 1, BIG + 2, BIG + 3, 100, 200, 201, 400, 401, 402])


@pytest.mark.parametrize(
    "name,attrs",
    [("GFM_Metals", {"to_cgs": 2.0}), ("HIMassFraction", {"mass_scaling": 1}), ("Temperature", {"length_scaling": 1})],
)
def test_scalar_convention_conflicts_are_rejected(shards, name, attrs):
    for path in shards:
        with h5py.File(path, "r+") as file:
            gas = file["PartType0"]
            if name not in gas:
                gas[name] = np.ones(4)
            gas[name].attrs.update(attrs)
    s = load_arepo(shards[0])
    with pytest.raises(ValueError, match="Inconsistent"):
        s.gas["temp" if name == "Temperature" else name]


def test_singleton_matrix_keeps_rank_in_stream_and_cannot_silently_collapse(shards):
    for path in shards:
        with h5py.File(path, "r+") as file:
            file["PartType0/Matrix"] = np.ones((4, 1))
    s = load_arepo(shards[0])
    with pytest.raises(ValueError, match="flatten"):
        s.gas["Matrix"]
    block = next(iter_arepo_particles(shards[0], fields=("Matrix",), field_units={"Matrix": "1"}))
    assert block["Matrix"].shape == (4, 1)


def test_material_type_three_uses_native_dark_matter_membership(tmp_path):
    path = tmp_path / "type3.hdf5"
    _material(path)
    with h5py.File(path, "r+") as file:
        del file["PartType3"]
        file["PartType3/ParticleIDs"] = np.array([310, 311], dtype="u8")
    s = load_arepo(path)
    np.testing.assert_array_equal(s.dm["iord"], [100, 200, 201, 310, 311])
    np.testing.assert_allclose(s.dm["mass"].in_units("Msol"), [1e10, 4e10, 4e10, 5e9, 5e9])
    for size in (1, 4):
        blocks = list(iter_arepo_particles(path, family=3, fields=("ParticleIDs", "Masses"), chunk_size=size))
        np.testing.assert_array_equal(np.concatenate([b["ParticleIDs"] for b in blocks]), [310, 311])
        np.testing.assert_allclose(np.concatenate([b["Masses"].in_units("Msol") for b in blocks]), [5e9, 5e9])
    with pytest.raises(ValueError, match="tracer"):
        inspect_arepo(path, family="tracer", fields=("ParticleIDs",))


@pytest.mark.parametrize("chunk_size", [1, 2, 8])
def test_explicit_formed_stars_match_the_live_selection(shards, chunk_size):
    live = load_arepo(shards[0])
    stars = live.star
    formed = stars[stars["aform"] > 0]
    np.testing.assert_array_equal(formed["iord"], [402, 412])
    fields = ("ParticleIDs", "Masses", "Coordinates")
    for sample, view in ((None, stars), ("formed_stars", formed)):
        options = {"family": "star", "fields": fields, "sample": sample}
        info = inspect_arepo(shards[0], **options)
        assert info.particle_type == 4 and info.sample == sample
        blocks = list(iter_arepo_particles(shards[0], **options, chunk_size=chunk_size))
        np.testing.assert_array_equal(np.concatenate([b["ParticleIDs"] for b in blocks]), view["iord"])
        for name, key, unit in (("Masses", "mass", "Msol"), ("Coordinates", "pos", "kpc")):
            values = np.concatenate([b[name].in_units(unit) for b in blocks])
            np.testing.assert_allclose(values, view[key].in_units(unit))
            if name == "Masses" and sample:
                assert values.sum() == pytest.approx(1.6e11)


@pytest.mark.parametrize("mixed", [True, False])
def test_type_three_requires_consistent_particle_evidence(shards, mixed):
    with h5py.File(shards[-1], "r+") as file:
        if mixed:
            del file["PartType3"]
        file["PartType3/ParticleIDs"] = [30, 31]
    with pytest.raises(ValueError, match="PartType3"):
        load_arepo(shards[0])
    with pytest.raises(ValueError, match="PartType3"):
        next(iter_arepo_particles(shards[0], family=3, fields=("TracerID",)))


def test_supplied_and_derived_temperatures_in_an_isolated_root(shards):
    root = load_arepo(shards[0])
    original = root.gas["temp_ideal"].in_units("K").copy()
    supplied = root.gas["temp"].in_units("K").copy()
    fork = isolated_root(root)
    estimate = fork.gas["temp_ideal"].in_units("K").copy()
    np.testing.assert_allclose(estimate, original)
    fork.gas["u"] *= 2
    np.testing.assert_allclose(fork.gas["temp_ideal"].in_units("K"), 2 * estimate)
    np.testing.assert_array_equal(fork.gas["temp"].in_units("K"), supplied)
    np.testing.assert_array_equal(root.gas["temp_ideal"].in_units("K"), original)
    np.testing.assert_array_equal(root.gas["temp"].in_units("K"), supplied)
