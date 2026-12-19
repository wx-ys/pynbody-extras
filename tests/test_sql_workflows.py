"""Scientific workflows and receipt guarantees shared by SQLite and PostgreSQL."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import event
from test_database import CountMass, write_snapshot
from test_database_members import MassBelow
from test_database_trees import catalogue
from test_result_versions import IDENTITY, snapshot
from test_sql_backends import url
from test_sublink import columns

from pynbodyext import Database
from pynbodyext.calculate import Pipeline
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.properties import ParamSum
from pynbodyext.sql import PostgreSQLBackend, SQLAlchemyResultStore, SQLiteBackend


def test_filtered_output_and_member_point_to_the_same_receipt(url, tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    mass = ParamSum("mass")
    recipe = Pipeline({"inner": mass.filter(MassBelow()), "all": mass})
    with Database(url) as db:
        source = db.register(sim, simulation="box", snapshot="99")
        ref = recipe.run(source).store_ref

    with Database(url, read_only=True) as db:
        source = db.snapshots["99"]
        hit = source.results.where(filter=MassBelow()).one()
        assert hit.output_path == ("inner",) and hit.ref.record_ref == ref
        member = source.members[MassBelow()]
        assert hit.members.one().origin.id == member.origin.id
        assert [use.ref for use in member.used_by] == [hit.ref]
        assert member.load()["mass"].tolist() == [1, 2]
        assert db.fetch(hit.ref).value["inner"] == 3


def test_catalogue_branch_retains_large_sublink_pointers(url, tmp_path):
    with Database(url) as db:
        cat, subhalo = catalogue(db, tmp_path / "snapshot_099", 99)
        locator = subhalo.object_locator
        db.import_sublink(columns(), name="galaxy", revision="v1", root=(99, 7), catalogues={99: cat})

    with Database(url) as db:
        tree = db.tree("galaxy", revision="v1")
        assert tree.root_key == (99, 7)
        assert [node.subhalo_id for node in tree.main_branch(tree.root_key)] == [2**53 + n for n in (17, 18, 19)]
        assert tree.object(tree.root_key).object_locator == locator
        timeline = tree.study(calculations={"mass": ParamSum("mass")}).run().timeline
        assert timeline.cell((99, 7), "mass").value == 3
        assert timeline.cell((97, 8), "mass").reason == "unbound_catalogue"


def test_snapshot_numbers_retain_the_full_sublink_range(url):
    source = columns()
    source["SnapNum"] = source["SnapNum"].astype("int64") + 2**32
    root = (2**32 + 99, 7)
    with Database(url) as db:
        db.import_sublink(source, name="large", revision="v1", root=root)
    with Database(url, read_only=True) as db:
        assert db.tree("large", revision="v1").root_key == root


def test_manual_save_recovery_after_reopen_publishes_once(url, tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    result = ParamSum("mass").filter(MassBelow()).run(sim)

    def interrupt(operation_id):
        raise OSError("interrupted before publication")

    with Database(url) as db:
        monkeypatch.setattr(db, "_finish_save", interrupt)
        with pytest.raises(DatabasePersistenceError) as failure:
            result.save(db, name="inner")
        ref = failure.value.result_ref
        assert ref.version_id is not None

    with Database(url) as db:
        source = db.snapshots["snap"]
        assert not db.results.where() and not list(source.members.where())
        db.recover(ref)
        db.recover(ref)
        assert source.results["inner"].store_ref == ref
        assert [use.ref.record_ref for use in source.members[MassBelow()].used_by] == [ref]
        assert db.versions(ref) == [ref] and db.runs == []


def test_study_collection_keeps_one_snapshot_during_refresh(url, tmp_path):
    sqlite = url.get_backend_name() == "sqlite"
    policy = SQLiteBackend if sqlite else PostgreSQLBackend

    class OneKeyPerPage(policy):
        def bind_limit(self, connection):
            return 1

    sim = write_snapshot(tmp_path / "snap")
    calculations = {"first": CountMass(scale=1), "last": CountMass(scale=2)}
    with Database(url, journal_mode="wal" if sqlite else None) as writer:
        refs = {label: calc.run(sim).save(writer) for label, calc in calculations.items()}
        with Database(url, read_only=True, backend=OneKeyPerPage()) as reader:
            source = reader.snapshots["snap"]
            study = reader.study(objects=[source], calculations=calculations)
            pages = 0
            refreshed = None

            @event.listens_for(reader._engine, "after_cursor_execute")
            def refresh_between_pages(connection, cursor, statement, *args):
                nonlocal pages, refreshed
                if f"FROM {reader._store.pointers_table.name} " in statement:
                    pages += 1
                    if pages == 1:
                        refreshed = calculations["last"].run(sim).save(writer)

            table = study.collect()
            assert pages == 2 and refreshed != refs["last"]
            assert table.cell(source, "last").ref.record_ref == refs["last"]
            assert study.collect().cell(source, "last").ref.record_ref == refreshed


def test_concurrent_saves_keep_both_payloads_and_one_current_pointer(url):
    store = SQLAlchemyResultStore(url)
    try:
        gate = Barrier(2)
        calc = ParamSum("mass")
        signature = calc.to_signature()
        results = [calc.run(snapshot(value)) for value in (6, 12)]

        def save(result):
            gate.wait(timeout=10)
            return store.store(result, sim_signature=IDENTITY, calculator_signature=signature)

        with ThreadPoolExecutor(max_workers=2) as pool:
            refs = list(pool.map(save, results))
        assert [store.fetch(ref).value for ref in refs] == [6, 12]
        assert set(store.list_versions(refs[0])) == set(refs)
        (current,) = store.list_refs()
        assert store.fetch(current).store_ref in refs
    finally:
        store.engine.dispose()
