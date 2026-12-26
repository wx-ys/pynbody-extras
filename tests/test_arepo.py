"""Inspect split cosmological AREPO snapshots before bounded regional reads."""

import h5py
import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import ArepoSnapshot, chunked_profile, inspect_arepo, iter_arepo_particles

BIG = 2**63 + 23


def _write(path, i=0, parts=1, *, gas=True):
    count = np.array([4 * int(gas), 1, 0, 2, 3, 0], dtype=np.uint32)
    with h5py.File(path, "w") as f:
        f.create_group("Header").attrs.update(
            Time=0.25,
            HubbleParam=0.5,
            BoxSize=20.0,
            NumFilesPerSnapshot=parts,
            NumPart_Total=count * parts,
            NumPart_ThisFile=count,
            NumPart_Total_HighWord=np.zeros(6, dtype=np.uint32),
            MassTable=[0.0, 0.5, 0.0, 0.25, 0.0, 0.0],
            UnitLength_in_cm=3.085678e21,
            UnitMass_in_g=1.989e43,
            UnitVelocity_in_cm_per_s=1e5,
        )
        f.create_group("Parameters").attrs["ComovingIntegrationOn"] = 1
        if gas:
            f["PartType0/Coordinates"] = [[19.0, 0, 0], [0, 0, 0], [3, 0, 0], [12, 0, 0]]
            f["PartType0/Velocities"] = np.ones((4, 3)) * 8
            f["PartType0/Density"] = np.full(4, 2.0)
            f["PartType0/Masses"] = np.arange(1.0, 5.0)
            f["PartType0/StarFormationRate"] = np.arange(4, dtype=np.float32)
            f["PartType0/ParticleIDs"] = np.arange(4, dtype=np.uint64) + np.uint64(BIG + i * 4)
            f["PartType0/Extra"] = np.full(4, 10.0)
        f["PartType1/ParticleIDs"] = [i]
        f["PartType3/TracerID"] = [1, 2]
        f["PartType3/ParentID"] = [4, 5]
        f["PartType4/ParticleIDs"] = [1, 2, 3]
        f["PartType4/GFM_StellarFormationTime"] = [-0.1, 0.0, 0.2]


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "snap_198.hdf5"
    _write(path)
    return path


@pytest.fixture
def reads(monkeypatch):
    calls = []
    original = h5py.Dataset.__getitem__

    def get(ds, key):
        calls.append((ds.name, key))
        return original(ds, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", get)
    return calls


def test_preflight_reads_no_particle_values_and_orders_shards(tmp_path, reads):
    paths = [tmp_path / f"snap_198.{i}.hdf5" for i in range(11)]
    for i, path in enumerate(paths):
        _write(path, i, 11)
    info = inspect_arepo(paths[9], family="dm", fields=("ParticleIDs", "Masses"))
    assert isinstance(info, ArepoSnapshot)
    assert not reads
    assert info.paths == tuple(paths)
    assert info.counts == (44, 11, 0, 22, 33, 0)
    assert (info.a, info.h, info.boxsize_kpc) == (0.25, 0.5, 10.0)
    assert info.fields == ("ParticleIDs", "Masses")
    blocks = list(iter_arepo_particles(tmp_path, family=1, fields=info.fields))
    np.testing.assert_array_equal(np.concatenate([b["ParticleIDs"] for b in blocks]), np.arange(11))
    for block in blocks:
        np.testing.assert_allclose(block["Masses"].in_units("Msol"), [1e10])
    assert all(name == "/PartType1/ParticleIDs" for name, _ in reads)


def test_periodic_sphere_skips_other_columns_and_preserves_ids(snapshot, reads):
    fields = ("ParticleIDs", "Coordinates", "Velocities", "Masses", "Density", "StarFormationRate", "Extra")
    blocks = list(
        iter_arepo_particles(
            snapshot,
            fields=fields,
            field_units={"Extra": "K a h^-1"},
            center=[0, 0, 0],
            radius="1 kpc",
            periodic=True,
            chunk_size=2,
        )
    )
    assert len(blocks) == 1
    block = blocks[0]
    assert tuple(block) == fields
    assert block["ParticleIDs"].dtype == np.uint64
    np.testing.assert_array_equal(block["ParticleIDs"], np.array([BIG, BIG + 1], dtype=np.uint64))
    np.testing.assert_allclose(block["Coordinates"].in_units("kpc")[:, 0], [9.5, 0.0])
    np.testing.assert_allclose(block["Velocities"].in_units("km s^-1"), 4)
    np.testing.assert_allclose(block["Masses"].in_units("Msol"), [2e10, 4e10])
    np.testing.assert_allclose(block["Density"].in_units("Msol kpc^-3"), 3.2e11)
    np.testing.assert_allclose(block["StarFormationRate"].in_units("Msol yr^-1"), [0, 1])
    np.testing.assert_allclose(block["Extra"].in_units("K"), 5)
    assert len(reads) == len(fields) + 1
    assert all(isinstance(s, slice) and s.stop - s.start <= 2 for _, s in reads)
    assert [name for name, s in reads if s.start == 2] == ["/PartType0/Coordinates"]


def test_region_boundaries_width_and_empty_profile(snapshot):
    def ids(**kwargs):
        return np.concatenate(
            [b["ParticleIDs"] for b in iter_arepo_particles(snapshot, fields=("ParticleIDs",), **kwargs)]
        ).tolist()

    assert ids(center=[0, 0, 0], radius=0.5, periodic=True) == [BIG + 1]
    assert ids(center=[0, 0, 0], radius=1, periodic=False) == [BIG + 1]
    assert ids(center=SimArray([500, 0, 0], "pc"), width=[2, 1, 1], periodic=True) == [BIG, BIG + 1]
    assert ids(center=[0, 0, 0], width=30, periodic=True) == list(range(BIG, BIG + 4))
    blocks = list(iter_arepo_particles(snapshot, fields=("Coordinates", "Density"), center=[4, 0, 0], radius=0.1))
    assert len(blocks) == 1 and blocks[0]["Coordinates"].shape == (0, 3)
    profile = chunked_profile(blocks, {"Density": [0, 1]}, ("Coordinates",))
    assert profile["total_count"] == 0
    assert profile["fields"]["Coordinates"]["mean"].shape == (1, 3)


@pytest.mark.parametrize("extent", ["radius", "width"])
def test_masked_region_extent_rejected_before_reading(snapshot, reads, extent):
    cut = {extent: np.ma.array(1.0, mask=True)}
    with pytest.raises(ValueError, match="mask"):
        next(iter_arepo_particles(snapshot, fields=("ParticleIDs",), center=[0, 0, 0], **cut))
    assert not reads


def test_unmasked_region_keeps_wrapped_units(snapshot):
    radius = np.ma.array(SimArray(1000.0, "pc"), mask=False)
    center = np.ma.array(SimArray([500.0, 0.0, 0.0], "pc"), mask=False)
    block = next(iter_arepo_particles(snapshot, fields=("ParticleIDs",), center=center, radius=radius))
    assert block["ParticleIDs"].tolist() == [BIG + 1]


def test_star_wind_and_tracers(snapshot):
    for family, ids in (("star", [3]), ("wind", [1, 2]), (4, [1, 2, 3])):
        it = iter_arepo_particles(snapshot, family=family, fields=("ParticleIDs",), chunk_size=1)
        np.testing.assert_array_equal(np.concatenate([b["ParticleIDs"] for b in it]), ids)
    tracer = next(iter_arepo_particles(snapshot, family="tracer", fields=("TracerID", "ParentID")))
    np.testing.assert_array_equal(tracer["ParentID"], [4, 5])
    with pytest.raises(ValueError, match="tracer|Tracer"):
        inspect_arepo(snapshot, family=3, fields=("Masses",))
    with pytest.raises(ValueError, match="tracer|Tracer"):
        next(iter_arepo_particles(snapshot, family="tracer", fields=("ParentID",), center=[0, 0, 0], radius=1))


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "HubbleParam",
        "NumPart_Total",
        "NumPart_Total_HighWord",
        "Coordinates",
        "Masses",
        "ParticleIDs",
        "ComovingIntegrationOn",
        "units",
    ],
)
def test_late_broken_shard_fails_before_first_dataset_read(tmp_path, reads, fault):
    a, b = [tmp_path / f"snap_198.{i}.hdf5" for i in range(2)]
    _write(a, 0, 2)
    if fault != "missing":
        _write(b, 1, 2)
        with h5py.File(b, "r+") as f:
            if fault == "ComovingIntegrationOn":
                f["Parameters"].attrs[fault] = 0
            elif fault in f["Header"].attrs:
                f["Header"].attrs[fault] = f["Header"].attrs[fault] + 1
            elif fault == "units":
                f["PartType0/Coordinates"].attrs["a_scaling"] = 0.0
            else:
                del f[f"PartType0/{fault}"]
                if fault == "Coordinates":
                    f["PartType0/Coordinates"] = np.zeros((4, 2))
                elif fault == "ParticleIDs":
                    f["PartType0/ParticleIDs"] = np.ones(4)
    with pytest.raises(ValueError):
        next(iter_arepo_particles(a, fields=("ParticleIDs", "Masses"), center=[0, 0, 0], radius=3))
    assert not reads


@pytest.mark.parametrize(
    "kwargs",
    [
        {"center": [0, 0, 0]},
        {"radius": 1},
        {"width": 1, "radius": 1, "center": [0, 0, 0]},
        {"width": [1, 0, 2], "center": [0, 0, 0]},
        {"radius": -1, "center": [0, 0, 0]},
        {"family": True},
        {"chunk_size": False},
        {"periodic": "True"},
        {"field_units": {"ParticleIDs": "1"}},
    ],
)
def test_invalid_arguments_rejected(snapshot, kwargs):
    with pytest.raises(ValueError):
        next(iter_arepo_particles(snapshot, fields=("ParticleIDs",), **kwargs))


def test_explicit_units_required_for_extra_columns(snapshot):
    with pytest.raises(ValueError, match="Extra"):
        inspect_arepo(snapshot, fields=("Extra",))


@pytest.mark.parametrize("key, value", [("to_cgs", 1.0), ("length_scaling", 0), ("velocity_scaling", 1)])
def test_inconsistent_physical_conventions_fail_preflight(snapshot, key, value, reads):
    with h5py.File(snapshot, "r+") as f:
        f["PartType0/Coordinates"].attrs[key] = value
    with pytest.raises(ValueError, match=key):
        inspect_arepo(snapshot, fields=("Coordinates",))
    assert not reads


def test_check_counts_even_for_an_empty_shard(tmp_path, reads):
    for i in range(2):
        path = tmp_path / f"snap.0{i}.hdf5"
        _write(path, i, 2, gas=i == 1)
        with h5py.File(path, "r+") as f:
            f["Header"].attrs["NumPart_Total"] = [4, 2, 0, 4, 6, 0]
    assert inspect_arepo(tmp_path, fields=("Masses",)).counts[0] == 4
    with h5py.File(tmp_path / "snap.00.hdf5", "r+") as f:
        f["PartType0/Masses"] = [1.0]
    with pytest.raises(ValueError, match="Masses"):
        inspect_arepo(tmp_path, fields=("Masses",))
    assert not reads


def test_full_width_selects_positive_half_period_once(snapshot):
    with h5py.File(snapshot, "r+") as f:
        f["PartType0/Coordinates"][2] = [10, 0, 0]
    block = next(iter_arepo_particles(snapshot, fields=("ParticleIDs",), center=[0, 0, 0], width="10 kpc"))
    assert block["ParticleIDs"].tolist() == list(range(BIG, BIG + 4))


def test_header_only_constant_mass(snapshot):
    with h5py.File(snapshot, "r+") as file:
        del file["PartType1"]
    (block,) = iter_arepo_particles(snapshot, family=1, fields=("Masses",))
    np.testing.assert_allclose(
        block["Masses"], [inspect_arepo(snapshot, family=1, fields=("Masses",)).constant_mass_msol]
    )


def test_empty_region_preserves_coordinate_dtype(snapshot):
    with h5py.File(snapshot, "r+") as file:
        file["Header"].attrs["Time"] = 0.5
        data = file["PartType0/Coordinates"][:].astype("f4")
        del file["PartType0/Coordinates"]
        file["PartType0/Coordinates"] = data

    def select(x):
        (block,) = iter_arepo_particles(snapshot, fields=("Coordinates",), center=[x, 0, 0], radius=0.1)
        return block["Coordinates"]

    empty, full = select(6), select(0)
    assert len(full) == 1 and len(empty) == 0
    assert empty.dtype == full.dtype
