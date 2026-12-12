"""Serial reuse of raw snapshots must never share a working particle array."""

import gc
import weakref
from pathlib import Path

import numpy as np
import pynbody
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot
from test_database_member_catalogue_workflows import make_catalogue_input

import pynbodyext as pe
from pynbodyext.calculate import PropertyBase
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum


@pytest.fixture
def sample(tmp_path):
    sim = make_catalogue_input(tmp_path / "snap_099")
    loads = []

    def load(path):
        root = pynbody.load(path)
        loads.append(weakref.ref(root))
        return root

    with pe.Database(tmp_path / "db") as db:
        root = db.register(sim, simulation="box", snapshot="99")
        cat = db.register_catalogue(root, HaloNumberCatalogue(sim, array="grp"), name="groups")
        cat.halos[42].subhalos.register(7, particles=sim[[2, 0, 0, 5]])
        cat.halos[43].subhalos.register(8, particles=sim[[3, 7]])
        db.bind_loader("default", load)
        yield db, root, cat, loads


def test_batches_share_only_raw_data_and_skip_complete_hits(sample):
    db, _, cat, loads = sample
    mass = ParamSum("mass")
    columns = {"M": mass.signature_key, "stars": mass.filter(FamilyFilter("star"))}
    with db.particle_cache() as cache:
        for study, total, stars in zip(
            db.study_batches(objects=cat.subhalos, calculations=columns, batch_size=1), [11, 12], [6, 8], strict=True
        ):
            assert len(study.plan()) == 2
            assert len(study.collect(missing="keep").cells(status="missing")) == 2
            page = study.run()
            np.testing.assert_allclose(page.column("M", units="Msol"), [total])
            np.testing.assert_allclose(page.column("stars", units="Msol"), [stars])
            assert len(loads) == 1
        assert (cache.hits, cache.misses) == (3, 1)
        cache.clear()
        assert mass.run(cat.subhalos[7]).from_store
        assert len(loads) == 1
        assert mass.run(cat.subhalos[7], mode="refresh").value.in_units("Msol") == 11
        assert mass.run(cat.subhalos[8], mode="manual").value.in_units("Msol") == 12
        assert (cache.hits, cache.misses) == (4, 2)
    cat.subhalos[7].load()
    cat.subhalos[8].load()
    assert len(loads) == 4


@PropertyBase.dataclass
class MutateRoot(PropertyBase):
    def calculate(self, sim, params=None):
        sim.ancestor["mass"][:] = -1
        sim.ancestor["pos"][:] = -1
        sim.properties["pollution"] = True
        raise ValueError("failed after mutation")


def test_failure_does_not_pollute_other_views_or_the_saved_frame(sample):
    db, root, cat, loads = sample
    obj = cat.subhalos[7]
    with db.particle_cache() as cache:
        with pytest.raises(Exception, match="failed after mutation|execution failed"):
            MutateRoot().run(obj, mode="manual")
        second = obj.load()
        np.testing.assert_array_equal(second.get_index_list(second.ancestor), [2, 0, 0, 5])
        np.testing.assert_allclose(second["mass"].in_units("Msol"), [3, 1, 1, 6])
        np.testing.assert_allclose(second["x"].in_units("kpc"), [6, 0, 0, 15])
        assert "pollution" not in second.properties
        assert cat.halos[42].load()._halo_number == 42
        stars = ParamSum("mass").filter(FamilyFilter("star"))
        assert stars.run(obj).value.in_units("Msol") == 6
        selected = obj.members["star"].load(frame="selection")
        selected.ancestor["mass"][:] = 0
        np.testing.assert_allclose(root.load()["mass"].in_units("Msol"), np.arange(1, 9))
        assert (cache.misses, len(loads)) == (1, 1)


def test_revision_replica_binding_and_eviction(sample, tmp_path):
    db, root, _, loads = sample
    other = db.register(pynbody.load(str(tmp_path / "snap_099")), simulation="box", snapshot="99", revision="v2")
    with db.particle_cache() as cache:
        root.load()
        other.load()
        root.load()
        assert len(loads) == 3
        db.bind_loader("default", pynbody.load)
        root.load()
        replica = tmp_path / "replica"
        replica.mkdir()
        db.register(make_catalogue_input(replica / "snap_099"), simulation="box", snapshot="99")
        with pytest.raises(ValueError, match="location"):
            root.load()
        locations = {Path(loc.uri): loc for loc in db._repo.get_input(root.input_id).locations}
        a, b = locations[tmp_path / "snap_099"], locations[replica / "snap_099"]
        assert Path(root.load(location_id=a.id).filename) == Path(a.uri)
        assert Path(root.load(location_id=b.id).filename) == Path(b.uri)
        assert (cache.hits, cache.misses) == (1, 5)


def test_bad_load_is_not_retained_or_retried_implicitly(sample, tmp_path):
    db, root, _, _ = sample
    bad = write_snapshot(tmp_path / "short" / "snap_099")
    calls = []

    def load(path):
        calls.append(path)
        return bad if len(calls) == 1 else pynbody.load(path)

    db.bind_loader("default", load)
    with db.particle_cache() as cache:
        with pytest.raises(ValueError, match="particle count changed"):
            root.load()
        assert len(root.load()) == 8
        assert len(calls) == cache.misses == 2


def test_scope_releases_cache_on_error_and_restores_outer_scope(sample):
    db, root, _, loads = sample
    with pytest.raises(RuntimeError, match="abort"), db.particle_cache() as outer:
        root.load()
        with db.particle_cache() as inner:
            root.load()
        root.load()
        assert (outer.hits, inner.hits, len(loads)) == (1, 0, 2)
        raise RuntimeError("abort")
    gc.collect()
    assert all(ref() is None for ref in loads)
    root.load()
    assert len(loads) == 3


def test_path_identity_and_pathlib_loader_survive_isolation(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    mass = ParamSum("mass")
    with pe.Database(tmp_path / "db") as db:
        ref = mass.run(sim).save(db)
        snap = db.snapshots["snapshot"]
        sim._filename = Path(sim.filename)
        db.bind_loader("default", lambda path: sim)
        with db.particle_cache():
            loaded = snap.load()
            assert loaded.filename == sim.filename
            assert loaded.partial_load == sim.partial_load
            loaded["mass"][:] = 0
            saved = mass.run(snap, mode="manual").save(db)
            assert saved.cache_key == ref.cache_key and saved.version_id != ref.version_id
            assert mass.run(snap).value.in_units("Msol") == 10
            assert sim["mass"].sum() == 10


def test_each_particle_request_reads_root_metadata_once_even_when_warm(sample, monkeypatch):
    db, root, _, loads = sample
    fetch = db._repo.get_input
    reads = []

    def record(input_id):
        reads.append(input_id)
        return fetch(input_id)

    monkeypatch.setattr(db._repo, "get_input", record)
    root.load()
    with db.particle_cache():
        root.load()
        root.load()
    assert len(loads) == 2
    assert reads == [root.input_id] * 3


def test_rejected_rebinding_leaves_a_warm_particle_cache_intact(sample):
    db, root, _, loads = sample
    with db.particle_cache() as cache:
        root.load()
        for name, loader in [("default", None), (" ", pynbody.load), (42, pynbody.load)]:
            with pytest.raises(ValueError, match="loader requires a nonempty name and callable"):
                db.bind_loader(name, loader)
        root.load()
        assert (cache.misses, cache.hits, len(loads)) == (1, 1, 1)


def test_loader_registry_does_not_translate_unrelated_type_errors(sample):
    class UnhashableName(str):
        __hash__ = None

    db, *_ = sample
    with pytest.raises(TypeError, match="unhashable"):
        db.bind_loader(UnhashableName("default"), pynbody.load)
