"""Scientific workflows and receipt guarantees shared by SQLite and PostgreSQL."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import test_sql_backends
from sqlalchemy import create_engine, event
from test_database import CountMass, write_snapshot
from test_database_members import MassBelow
from test_database_trees import catalogue
from test_result_versions import IDENTITY, snapshot
from test_sublink import columns

from pynbodyext import Database
from pynbodyext.calculate import Pipeline
from pynbodyext.calculate.store import SignatureMismatchError
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.properties import ParamSum
from pynbodyext.sql import PostgreSQLBackend, SQLAlchemyResultStore, SQLiteBackend

url = test_sql_backends.url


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
        assert len(source.results) == 0
        assert ref.version_id not in repr(source.results)
        db.recover(ref)
        db.recover(ref)
        assert source.results["inner"].store_ref == ref
        assert len(source.results) == 1
        assert ref.version_id in repr(source.results)
        assert [use.ref.record_ref for use in source.members[MassBelow()].used_by] == [ref]
        assert db.versions(ref) == [ref] and db.runs == []


def test_interrupted_reuse_does_not_hide_a_published_version(url, tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    with Database(url) as db:
        source = db.register(sim, simulation="box", snapshot="99")
        mass = ParamSum("mass")
        first = mass.run(source).store_ref
        monkeypatch.setattr(db, "_finish_save", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(DatabasePersistenceError) as failed:
            mass.run(source)
        assert failed.value.result_ref == first
        assert len(source.results) == 1
        assert first.version_id in repr(source.results)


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


def _record_cursors(engine):
    cursors = []

    @event.listens_for(engine, "after_execute")
    def observe(conn, clause, multiparams, params, options, rows):
        if rows.returns_rows and "record_json" in rows.keys():
            cursors.append(rows)

    return cursors


@pytest.mark.parametrize("autocommit", [False, True])
def test_sql_listing_prepares_only_autocommit_postgres_connections(autocommit):
    driver = SimpleNamespace(autocommit=autocommit)
    conn = Mock(default_isolation_level="REPEATABLE READ", connection=SimpleNamespace(driver_connection=driver))
    PostgreSQLBackend()._prepare_record_stream(conn)
    if autocommit:
        conn.execution_options.assert_called_once_with(isolation_level=conn.default_isolation_level)
    else:
        conn.execution_options.assert_not_called()


@pytest.mark.parametrize("option_engine", [False, True])
def test_sql_listing_preserves_caller_autocommit_engine(url, option_engine):
    with Database(url) as writer:
        calc = ParamSum("mass")
        ref = writer._store.store(
            calc.run(snapshot(6)), sim_signature=IDENTITY, calculator_signature=calc.to_signature()
        )

    if option_engine:
        engine = create_engine(url).execution_options(isolation_level="AUTOCOMMIT")
    else:
        engine = create_engine(url, isolation_level="AUTOCOMMIT")
    sqlite = url.get_backend_name() == "sqlite"
    try:
        store = SQLAlchemyResultStore(engine, create=False)
        modes = []

        @event.listens_for(engine, "before_cursor_execute")
        def observe(conn, cursor, statement, params, context, many):
            if "record_json" in statement:
                driver = conn.connection.driver_connection
                modes.append(driver.isolation_level is None if sqlite else driver.autocommit)
                if not sqlite:
                    assert cursor.name

        assert store.list_versions(ref) == [ref]
        assert store.list_refs() == [replace(ref, version_id=None)]
        assert modes == [sqlite, sqlite]
        with engine.connect() as conn:
            driver = conn.connection.driver_connection
            assert driver.isolation_level is None if sqlite else driver.autocommit
    finally:
        engine.dispose()


@pytest.mark.parametrize("history", [False, True], ids=["current", "versions"])
def test_sql_listing_streams_one_snapshot_during_refresh(url, monkeypatch, history):
    journal = "wal" if url.get_backend_name() == "sqlite" else None
    with Database(url, journal_mode=journal) as writer, Database(url, read_only=True) as reader:
        calc = ParamSum("mass")
        result = calc.run(snapshot(6))
        signature = calc.to_signature()

        def save(index):
            identity = IDENTITY if history else ("sim", (index, True, str(index)))
            return writer._store.store(result, sim_signature=identity, calculator_signature=signature)

        refs = [save(index) for index in range(20)]
        addresses = [replace(ref, version_id=None) for ref in refs]
        cursors = _record_cursors(reader._engine)
        decode = reader._store._decode_row
        refreshed = None

        def refresh_on_first_row(row):
            nonlocal refreshed
            if refreshed is None:
                (rows,) = cursors
                assert rows.cursor is not None, "listing consumed all rows before checking the first"
                options = rows.context.execution_options
                assert options["stream_results"] and 0 < options["yield_per"] < len(refs)
                if url.get_backend_name() == "postgresql":
                    assert rows.cursor.name  # psycopg server-side cursor
                # Replacing the penultimate pointer also changes the listing order.
                refreshed = save(len(refs) - 2)
            return decode(row)

        monkeypatch.setattr(reader._store, "_decode_row", refresh_on_first_row)
        if history:
            assert reader.versions(refs[0]) == refs
            assert reader.versions(refs[0]) == [*refs, refreshed]
        else:
            assert reader._store.list_refs() == addresses
            assert reader._store.list_refs() == [*addresses[:-2], addresses[-1], addresses[-2]]
        assert len(cursors) == 2
        assert all(rows.closed and rows.connection.closed for rows in cursors)


@pytest.mark.parametrize("history", [False, True], ids=["current", "versions"])
@pytest.mark.parametrize("corruption", ["version", "typed-identity"])
def test_sql_listing_rejects_corrupt_record_and_releases_cursor(url, history, corruption):
    store = SQLAlchemyResultStore(url)
    try:
        calc = ParamSum("mass")
        ref = store.store(calc.run(snapshot(6)), sim_signature=IDENTITY, calculator_signature=calc.to_signature())
        versions = store.versions_table
        record = store._get_version(ref.version_id)
        if corruption == "version":
            record.version_id = "different-version"
        else:
            record.sim_signature = ("sim", "versions", (7, 1, "7"))
            assert record.sim_signature == IDENTITY and record.ref != ref
        with store.engine.begin() as conn:
            stmt = versions.update().where(versions.c.version_id == ref.version_id)
            conn.execute(stmt.values(record_json=record.to_json()))

        cursors = _record_cursors(store.engine)
        with pytest.raises(SignatureMismatchError, match="stored version metadata"):
            if history:
                store.list_versions(ref)
            else:
                store.list_refs()
        (rows,) = cursors
        assert rows.closed and rows.connection.closed
    finally:
        store.engine.dispose()
