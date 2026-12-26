"""Catalogue browsing records names and exact selections without eager halo loads."""
from __future__ import annotations

import gc
import weakref

import numpy as np
import pynbody
import pytest
from pynbody.halo import HaloCatalogue
from pynbody.halo.number_array import HaloNumberCatalogue

import pynbodyext as pe
from pynbodyext.calculate.runtime.persistence import capture_input
from pynbodyext.properties import ParamSum
from test_database import write_snapshot


@pytest.fixture(scope="module")
def catalogue_snapshot(tmp_path_factory):
    path = tmp_path_factory.mktemp("catalogues") / "snapshot_099"
    write_snapshot(path)
    return path


@pytest.fixture
def env(tmp_path, catalogue_snapshot):
    # Share only the on-disk source. Tests mutate the arrays and database.
    sim = pynbody.load(str(catalogue_snapshot))
    sim.physical_units()
    sim['grp'] = np.array([5, 5, 8, -1])
    catalogue = HaloNumberCatalogue(sim, array='grp', ignore=-1)
    with pe.Database(tmp_path/'db') as db:
        db._record_input(capture_input(sim))
        yield db, db.snapshots['snapshot_099'], sim, catalogue


def test_catalogue_setup_registers_the_path_without_saving_a_result(env):
    db, snap, sim, _ = env
    assert not db.runs
    assert len(snap.results) == 0
    np.testing.assert_array_equal(snap.load()["mass"], sim["mass"])


def test_register_and_browse_do_not_materialize_halos(env, monkeypatch):
    db, snap, sim, catalogue = env
    ParamSum('mass').run(sim).save(db)
    assert len(snap.results) == 1
    def forbidden(*args):
        raise AssertionError('halo membership loaded')
    monkeypatch.setattr(HaloNumberCatalogue, '__getitem__', forbidden)
    cat = db.register_catalogue(snap, catalogue, name='groups', revision='r1')
    assert len(snap.catalogues) == 1
    assert snap.catalogues['groups'].key == cat.key
    assert len(cat.halos) == 2
    assert [halo.number for halo in cat.halos] == [5, 8]
    assert snap.halos[5].number == 5
    assert 'groups' in repr(snap.catalogues)
    assert '5' in repr(cat.halos)
    assert len(cat.halos[5].results) == 0
    assert '0 results' in repr(cat.halos[5].results)
    with pytest.raises(KeyError):
        cat.halos[5].results[ParamSum('mass')]
    with pytest.raises(KeyError):
        cat.halos[0]
    with pytest.raises(KeyError):
        cat.halos['5']
    assert len(cat.subhalos) == 0


def test_catalogue_registration_keeps_keys_without_decoding_memberships(env, monkeypatch):
    from unittest.mock import Mock

    import pynbodyext.database.catalogues as api
    from pynbodyext.database.models import CatalogueBinding

    db, snap, sim, catalogue = env
    decoder = Mock(wraps=api.json)
    monkeypatch.setattr(api, "json", decoder)
    cat = db.register_catalogue(snap, catalogue, name="groups")
    with db._repo.session() as session:
        text = session.get(CatalogueBinding, cat.catalogue_id).adapter_json
    assert text not in [call.args[0] for call in decoder.loads.call_args_list]
    assert [halo.number for halo in cat.halos] == list(catalogue.keys())


def test_automatic_catalogue_revision_uses_original_membership_bytes(env):
    import hashlib

    from pynbodyext.database.models import CatalogueBinding

    db, snap, sim, catalogue = env
    ParamSum("mass").run(catalogue[5]).save(db)
    cat = snap.catalogues["HaloNumberCatalogue"]
    original = (
        '{"array": "grp", "ignore": -1, "keys": [5, 8], "memberships": [5, 5, 8, -1], '
        '"schema": "pynbodyext.database.halo-number/v1"}'
    )
    with db._repo.session() as session:
        assert session.get(CatalogueBinding, cat.catalogue_id).adapter_json == original
    assert cat._row.revision == hashlib.sha256(original.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("keys", [[5, 5], [5, 5, 8], [5], [5, 9], [5, 8, -1]])
def test_capture_and_replay_reject_the_same_invalid_halo_ids(env, monkeypatch, keys):
    import json

    from pynbodyext.database.models import CatalogueBinding

    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name="groups")
    monkeypatch.setattr(catalogue, "keys", lambda: keys)
    with pytest.raises(ValueError, match="membership changed since its creation"):
        db.register_catalogue(snap, catalogue, name="invalid")
    with db._repo.session() as session, session.begin():
        binding = session.get(CatalogueBinding, cat.catalogue_id)
        binding.adapter_json = json.dumps({**json.loads(binding.adapter_json), "keys": keys})
    with pytest.raises(ValueError, match="IDs conflict with captured membership"):
        cat.halos.register(5)


@pytest.mark.parametrize("bind_particles", [False, True])
def test_halo_registration_reads_membership_once_and_revalidates(env, bind_particles):
    from sqlalchemy import event

    from pynbodyext.database.models import CatalogueBinding

    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name="groups")
    particles = sim[[0, 1]] if bind_particles else None
    reads = []

    @event.listens_for(db._engine, "before_cursor_execute")
    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and "adapter_json" in statement:
            reads.append(statement)

    assert cat.halos.register(5, particles=particles).number == 5
    assert len(reads) == 1
    with db._repo.session() as session, session.begin():
        session.get(CatalogueBinding, cat.catalogue_id).adapter_json = "{}"
    reads.clear()
    with pytest.raises(ValueError, match="invalid catalogue replay adapter"):
        cat.halos.register(5, particles=particles)
    assert len(reads) == 1


def test_materialization_freezes_indices_and_reopens_without_catalogue(env, tmp_path):
    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name='groups')
    halo = cat.halos[5]
    np.testing.assert_allclose(halo.load()['mass'], [1., 2.])
    first = ParamSum('mass').run(halo)
    assert first.value == 3.
    assert halo.results[ParamSum('mass')].store_ref == first.store_ref
    with pe.Database(tmp_path/'db') as reopened:
        halo2 = reopened.snapshots['snapshot_099'].halos[5]
        np.testing.assert_allclose(halo2.load()['mass'], [1., 2.])
        def forbidden(path):
            raise AssertionError('particle loader invoked')
        reopened.bind_loader('default', forbidden)
        assert ParamSum('mass').run(halo2).store_ref == first.store_ref
        assert halo2.results[ParamSum('mass')].value == 3.


def test_unmaterialized_object_reopens_using_copied_membership(env, tmp_path):
    db, snap, sim, catalogue = env
    db.register_catalogue(snap, catalogue, name='groups')
    sim['grp'][:] = 99
    with pe.Database(tmp_path/'db') as reopened:
        halo = reopened.snapshots['snapshot_099'].halos[8]
        np.testing.assert_allclose(halo.load()['mass'], [3.])


def test_halo_result_lookup_validates_membership_once_per_call(env):
    from sqlalchemy import event

    from pynbodyext.database.models import ObjectSelection
    from pynbodyext.orm.models import Selection

    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name="groups")
    host = cat.halos[5]
    sub = host.subhalos.register(42, particles=sim[[1, 0, 1]])
    calc = ParamSum("mass")
    saved = calc.run(sub)
    saved.save(db, name="mass")
    results = sub.results
    db.bind_loader("default", lambda path: pytest.fail("lookup loaded particles"))
    reads = []

    @event.listens_for(db._engine, "before_cursor_execute")
    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.startswith("SELECT") and Selection.__tablename__ in statement:
            reads.append(statement)

    for key in (calc, "mass", calc.to_signature()):
        reads.clear()
        assert results[key].store_ref == saved.store_ref
        assert len(reads) == 1

    # Handles must still validate the binding on the next call.
    with db._repo.session() as session, session.begin():
        session.get(ObjectSelection, sub.object_id).input_id = snap.input_id
    with pytest.raises(ValueError, match="binding conflicts"):
        results.get("mass")


def test_catalogue_namespaces_and_default_are_explicit(env):
    db, snap, sim, first_cat = env
    first = db.register_catalogue(snap, first_cat, name='groups', revision='r1')
    sim['other_grp'] = np.array([5, 8, 5, -1])
    second_cat = HaloNumberCatalogue(sim, array='other_grp', ignore=-1)
    second = db.register_catalogue(snap, second_cat, name='groups', revision='r2')
    assert first.key != second.key
    with pytest.raises(ValueError, match='ambiguous'):
        snap.catalogues['groups']
    with pytest.raises(ValueError, match='ambiguous'):
        snap.halos
    assert snap.catalogues[first.key].catalogue_id == first.catalogue_id
    a = ParamSum('mass').run(first.halos[5])
    b = ParamSum('mass').run(second.halos[5])
    assert a.value == 3. and b.value == 4.
    assert a.store_ref != b.store_ref
    db.set_default_catalogue(snap, second.key)
    assert snap.halos[5].key == second.halos[5].key


@pytest.mark.parametrize("kind", ["halos", "subhalos"])
def test_snapshot_catalogue_shortcuts_validate_one_inventory_per_lookup(env, monkeypatch, kind):
    from unittest.mock import Mock

    db, snap, sim, catalogue = env
    read = Mock(wraps=db._repo.catalogues)
    monkeypatch.setattr(db._repo, "catalogues", read)
    with pytest.raises(KeyError, match="no registered catalogues"):
        getattr(snap, kind)
    assert read.call_count == 1

    first = db.register_catalogue(snap, catalogue, name="first")
    second = db.register_catalogue(snap, catalogue, name="second")
    with pytest.raises(ValueError, match="ambiguous"):
        getattr(snap, kind)
    for cat in (second, first):
        db.set_default_catalogue(snap, cat.key)
        read.reset_mock()
        assert getattr(snap, kind)._catalogue.catalogue_id == cat.catalogue_id
        read.assert_called_once_with(snap.input_id)


@pytest.mark.parametrize("target", ["snapshot", "halo"])
def test_handle_repr_reads_one_live_metadata_row(env, monkeypatch, target):
    from unittest.mock import Mock

    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name="groups")
    if target == "halo":
        obj = cat.halos[5]
        expected = f"<halo 5 catalogue='groups' key={obj.key!r}>"
        method, row_id = "get_catalogue", cat.catalogue_id
    else:
        obj = snap
        expected = f"<snapshot 'snapshot_099' key={snap.key!r}>"
        method, row_id = "get_input", snap.input_id
    read = Mock(wraps=getattr(db._repo, method))
    monkeypatch.setattr(db._repo, method, read)
    for _ in range(2):
        read.reset_mock()
        assert repr(obj) == expected
        read.assert_called_once_with(row_id)


def test_same_membership_can_share_exact_input_but_not_catalogue_handles(env):
    db, snap, sim, catalogue = env
    a = db.register_catalogue(snap, catalogue, name='a')
    b = db.register_catalogue(snap, catalogue, name='b')
    one = ParamSum('mass').run(a.halos[5])
    two = ParamSum('mass').run(b.halos[5])
    assert a.halos[5].key != b.halos[5].key
    assert one.store_ref == two.store_ref


def test_registration_rejects_membership_drift_without_new_revision(env):
    db, snap, sim, catalogue = env
    db.register_catalogue(snap, catalogue, name='groups', revision='r1')
    sim['grp'][:] = [5, 8, 5, -1]
    changed = HaloNumberCatalogue(sim, array='grp', ignore=-1)
    with pytest.raises(ValueError, match='revision|membership'):
        db.register_catalogue(snap, changed, name='groups', revision='r1')
    np.testing.assert_allclose(snap.halos[5].load()['mass'], [1., 2.])


def test_registration_does_not_retain_snapshot_or_catalogue(env):
    db, snap, original_sim, original_cat = env
    # Separate weak-reference check independent of the fixture's strong references.
    other = write_snapshot(db.path.parent / 'other')
    other['grp'] = np.array([1, 1, 2, 2])
    cat = HaloNumberCatalogue(other)
    ParamSum('mass').run(other).save(db)
    db.register_catalogue(db.snapshots['other'], cat, name='groups')
    weak_sim, weak_cat = weakref.ref(other), weakref.ref(cat)
    del other, cat
    gc.collect()
    assert weak_sim() is None and weak_cat() is None
    assert len(db.snapshots['other'].halos) == 2


def test_unsupported_catalogue_and_wrong_root_fail_before_registration(env):
    db, snap, sim, catalogue = env
    with pytest.raises((TypeError, NotImplementedError), match='adapter|catalogue'):
        db.register_catalogue(snap, object(), name='bad')
    class UnknownCatalogue(HaloCatalogue):
        pass
    unknown = UnknownCatalogue(sim, catalogue.number_mapper)
    with pytest.raises(NotImplementedError, match='adapter'):
        db.register_catalogue(snap, unknown, name='unknown')
    other = write_snapshot(db.path.parent / 'other')
    other['grp'] = np.array([1, 1, 2, 2])
    with pytest.raises(ValueError, match='root|snapshot'):
        db.register_catalogue(snap, HaloNumberCatalogue(other), name='wrong')
    assert len(snap.catalogues) == 0


def test_associate_raw_halo_only_with_registered_catalogue(env):
    from pynbodyext.database.catalogues import associate_halo

    db, snap, sim, catalogue = env
    raw = catalogue[5]
    data = db._record_input(capture_input(raw))
    assert associate_halo(db, raw, data.id) is False
    db.register_catalogue(snap, catalogue, name='groups')
    assert associate_halo(db, raw, data.id) is True
    assert snap.halos[5]._materialized().input_id == data.id


def test_saved_live_halo_automatically_registers_supported_catalogue(env):
    import pynbodyext.database.catalogues as api

    db, snap, sim, catalogue = env
    raw = catalogue[8]
    data = db._record_input(capture_input(raw))
    assert api.associate_saved_catalogue(db, catalogue, 8, data.id)
    assert snap.halos[8].input_id == data.id
    assert len(snap.catalogues) == 1
    assert api.associate_saved_catalogue(db, catalogue, 8, data.id)
    assert len(snap.catalogues) == 1


def test_registered_subhalo_browses_and_replays_only_explicit_selection(env):
    from pynbodyext.database.models import ObjectSelection
    db, snap, sim, catalogue = env
    cat = db.register_catalogue(snap, catalogue, name='groups')
    host = cat.halos[5]
    metadata = db._repo.register_catalogue_object(cat.catalogue_id, 12, kind='subhalo', host_id=host.object_id)
    subhalo = cat.subhalos[12]
    assert len(cat.subhalos) == 1
    assert len(host.subhalos) == 1
    assert subhalo.number == 12
    assert len(subhalo.results) == 0
    with pytest.raises(NotImplementedError, match='subhalo'):
        subhalo.load()
    saved = ParamSum('mass').run(sim[[2]], database=db)
    selected = next(item for item in snap.selections if item._row.signature == saved.store_ref.sim_signature)
    with db._repo.session() as session, session.begin():
        session.add(ObjectSelection(object_id=metadata.id, input_id=selected.input_id))
    np.testing.assert_allclose(subhalo.load()['mass'], [3.])
    assert subhalo.results[ParamSum('mass')].store_ref == saved.store_ref
    assert ParamSum('mass').run(subhalo).from_store


def test_logical_catalogue_registration_does_not_bind_an_unrelated_root(env):
    db, snap, sim, catalogue = env
    logical = db.register(sim, simulation='simulation', snapshot='099')
    other = write_snapshot(db.path.parent / 'other')
    other['grp'] = np.array([5, 5, 8, -1])
    unrelated = HaloNumberCatalogue(other, ignore=-1)
    with pytest.raises(ValueError, match='root|snapshot|location'):
        db.register_catalogue(logical, unrelated, name='wrong')
    assert len(logical.catalogues) == 0


def test_uint64_halo_ids_keep_distinct_memberships(tmp_path):
    sim = write_snapshot(tmp_path/'snapshot_099')
    sim['grp'] = np.array([2**64-1, 2**64-2, 0, 0], dtype=np.uint64)
    cat = HaloNumberCatalogue(sim, ignore=0)
    with pe.Database(tmp_path/'db') as db:
        ParamSum('mass').run(sim).save(db)
        stored = db.register_catalogue(db.snapshots['snapshot_099'], cat, name='big-ids')
        np.testing.assert_allclose(stored.halos[2**64-1].load()['mass'], [1.])
        np.testing.assert_allclose(stored.halos[2**64-2].load()['mass'], [2.])


def test_first_halo_load_accepts_explicit_logical_location(tmp_path):
    first = write_snapshot(tmp_path/'a'/'snapshot_099')
    second = write_snapshot(tmp_path/'b'/'snapshot_099')
    first['grp'] = np.array([5, 5, 8, -1], dtype=np.int64)
    cat = HaloNumberCatalogue(first, ignore=-1)
    with pe.Database(tmp_path/'db') as db:
        snap = db.register(first, simulation='sim-A', snapshot='099')
        db.register(second, simulation='sim-A', snapshot='099')
        stored = db.register_catalogue(snap, cat, name='groups')
        location = db._repo.get_input(snap.input_id).locations[0].id
        np.testing.assert_allclose(stored.halos[5].load(location_id=location)['mass'], [1., 2.])


def test_first_halo_run_loads_particles_once_and_records_load_failure(env):
    db, snap, sim, cat = env
    stored = db.register_catalogue(snap, cat, name='groups')
    calls = []
    def loader(path):
        calls.append(path)
        return pynbody.load(path)
    db.bind_loader('default', loader)
    assert ParamSum('mass').run(stored.halos[5]).value == 3.
    assert len(calls) == 1
    db.bind_loader('default', lambda _: (_ for _ in ()).throw(OSError('offline')))
    with pytest.raises(OSError, match='offline'):
        ParamSum('mass').run(stored.halos[8])
    assert db.runs[-1].status == 'failed'


def test_registered_exact_halo_result_count(env, monkeypatch):
    db, snap, sim, catalogue = env
    calc = ParamSum("mass")
    calc.run(catalogue[5]).save(db)
    other = db.register_catalogue(snap, catalogue, name="alternate", revision="r1")

    def forbidden(*args):
        raise AssertionError("loaded particles for a count")

    monkeypatch.setattr(HaloNumberCatalogue, "__getitem__", forbidden)
    results = other.halos[5].results
    assert results[calc].value == 3
    assert len(results) == 1
    assert "1 result" in repr(results)
