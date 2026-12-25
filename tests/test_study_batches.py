"""Bounded Study definitions over streams and typed catalogue objects."""

from __future__ import annotations

import numpy as np
import pytest
from pynbody.halo.number_array import HaloNumberCatalogue
from sqlalchemy import event
from test_database import CountMass, write_snapshot

import pynbodyext as pe
from pynbodyext.orm.models import CatalogueObject
from pynbodyext.properties import ParamSum


def test_study_batches_consume_one_page_and_freeze_columns_at_first_iteration(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        rows = [db.register(sim, simulation="box", snapshot=step) for step in ("101", "099", "100")]
        expected = db.study(objects=rows, calculations={"key": ParamSum("mass"), "alias": CountMass().to_signature()})
        consumed = []

        def stream():
            for obj in expected.objects:
                consumed.append(obj)
                yield obj

        columns = {"key": ParamSum("mass").signature_key}
        batches = db.study_batches(objects=stream(), calculations=columns, batch_size=2)
        assert not consumed
        signature = CountMass().to_signature()
        columns["alias"] = signature
        first = next(batches)
        assert tuple(consumed) == first.objects == expected.objects[:2]
        columns.clear()
        signature.as_dict()["payload"].clear()
        with pytest.raises(ValueError, match="recipe"):
            signature.payload.clear()
        last = next(batches)
        assert last.objects == expected.objects[2:]
        assert next(batches, None) is None
        for batch in (first, last):
            assert tuple(batch.calculations) == ("key", "alias")
            assert (
                batch.definition_id == db.study(objects=batch.objects, calculations=expected.calculations).definition_id
            )
        assert db.runs == []
        assert list(db.study_batches(objects=[], calculations={}, batch_size=1)) == []


@pytest.mark.parametrize("size", [True, 0, -1, 1.5, "2"])
def test_study_batches_reject_invalid_sizes_before_reading(size, tmp_path):
    def forbidden():
        pytest.fail("invalid batch consumed input")
        yield

    with pe.Database(tmp_path / "db") as db, pytest.raises(ValueError, match="batch_size"):
        next(db.study_batches(objects=forbidden(), calculations={}, batch_size=size))


def test_study_batches_preserve_exact_identity_and_live_bindings_per_batch(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        row = db.register(sim, simulation="box", snapshot="99")
        (ref,) = db.study(objects=[row], calculations={}).objects
        with pytest.raises(ValueError, match="duplicate"):
            next(db.study_batches(objects=[row, ref], calculations={}, batch_size=2))
        calc = CountMass()
        batches = db.study_batches(objects=[row, ref], calculations={"mass": calc}, batch_size=1)
        first = next(batches)
        result = first.run().cell(row, "mass")
        second = next(batches)
        assert second.definition_id == first.definition_id
        assert second.collect().cell(ref, "mass").ref == result.ref
        calc.scale = 2
        with pytest.raises(ValueError, match="signature"):
            second.plan()
        with pe.Database(tmp_path / "other") as foreign, pytest.raises(ValueError, match="database"):
            next(foreign.study_batches(objects=[ref], calculations={}, batch_size=1))


def test_catalogue_batches_page_by_id_and_preserve_host_and_typed_ids(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    sim["grp"] = np.array([5, 5, 5, 8])
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="99")
        cat = db.register_catalogue(snap, HaloNumberCatalogue(sim, array="grp"), name="groups")
        host = cat.halos[5]
        first = host.subhalos.register(7, particles=sim[[0]])
        cat.halos[8].subhalos.register(42)
        second = host.subhalos.register("7", particles=sim[[1]])
        third = host.subhalos.register(2**60 + 1, particles=sim[[2]])
        expected = db.study(objects=[first, second, third], calculations={}).objects
        pages = []

        def capture(conn, cursor, statement, params, *unused):
            if f"FROM {CatalogueObject.__tablename__}" in statement:
                pages.append((statement, params))

        db.bind_loader("default", lambda *_: pytest.fail("study creation loaded particles"))
        event.listen(db._engine, "before_cursor_execute", capture)
        try:
            batches = db.study_batches(objects=host.subhalos, calculations={}, batch_size=2)
            assert pages == []
            assert next(batches).objects == expected[:2]
            assert len(pages) == 1
            assert next(batches).objects == expected[2:]
            assert next(batches, None) is None
        finally:
            event.remove(db._engine, "before_cursor_execute", capture)
        assert len(pages) == 2
        assert all("LIMIT" in sql and params[-2:] == (2, 0) for sql, params in pages)
        assert ".id > ?" in pages[1][0] and second.object_id in pages[1][1]
        all_children = db.study_batches(objects=cat.subhalos, calculations={}, batch_size=1)
        assert next(all_children).objects == expected[:1]
        with pytest.raises(NotImplementedError, match="particle selection"):
            next(all_children)


def test_catalogue_batches_reject_corrupt_host_on_its_own_page(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    sim["grp"] = np.array([5, 5, 5, 8])
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="99")
        groups = HaloNumberCatalogue(sim, array="grp")
        cat = db.register_catalogue(snap, groups, name="groups")
        other = db.register_catalogue(snap, groups, name="other")
        first = cat.halos[5].subhalos.register(7, particles=sim[[0]])
        second = cat.halos[5].subhalos.register(8, particles=sim[[1]])
        with db._repo.session() as session, session.begin():
            session.get(CatalogueObject, second.object_id).host_id = other.halos[5].object_id
        with pytest.raises(ValueError, match="same catalogue"):
            list(cat.subhalos)
        batches = db.study_batches(objects=cat.subhalos, calculations={}, batch_size=1)
        assert next(batches).objects == db.study(objects=[first], calculations={}).objects
        with pytest.raises(ValueError, match="same catalogue"):
            next(batches)
