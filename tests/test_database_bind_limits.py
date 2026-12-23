"""Database metadata operations must respect the active SQLite connection's bind limit."""

import sqlite3

import numpy as np
import pynbody
import pytest
from sqlalchemy import event
from test_database import CountMass, write_snapshot
from test_database_members import MassBelow

import pynbodyext as pe
from pynbodyext.calculate import Pipeline
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


def limit_binds(db, count):
    event.listen(db._engine, "checkout", lambda conn, *_: conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, count))


@pytest.fixture
def named_results(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as writer:
        with writer._engine.connect() as conn:
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")
        calculations = {f"mass_{i}": CountMass(scale=i) for i in range(1, 13)}
        refs = {label: calc.run(sim).save(writer, name=label) for label, calc in calculations.items()}
        with pe.Database(writer.path, read_only=True) as reader:
            limit_binds(reader, 8)
            yield writer, reader, calculations, refs


def test_study_batches_pin_all_pointers_in_one_read_snapshot(named_results):
    writer, reader, calculations, refs = named_results
    obj = next(iter(reader.snapshots))
    study = reader.study(objects=[obj], calculations=calculations)
    refreshed = []

    @event.listens_for(reader._engine, "after_cursor_execute")
    def refresh_last_column(conn, cursor, sql, *args):
        if not refreshed and f"FROM {reader._store._table.name} " in sql:
            refreshed.append(calculations["mass_12"].run(writer.snapshots[obj.key], mode="refresh").store_ref)

    table = study.collect()
    assert [table.cell(obj, label).ref.record_ref for label in calculations] == list(refs.values())
    assert refreshed[0] != refs["mass_12"]
    assert study.collect().cell(obj, "mass_12").ref.record_ref == refreshed[0]


def test_alias_listing_reserves_a_bind_for_input_id(named_results):
    _, reader, _, refs = named_results
    lines = repr(next(iter(reader.snapshots)).results).splitlines()[1:]
    assert {line.split(" | ", 1)[0] for line in lines} == set(refs)


def test_listing_filters_pending_refreshes_in_one_bounded_metadata_snapshot(named_results, monkeypatch):
    writer, reader, calculations, refs = named_results
    source = next(iter(writer.snapshots))
    results = next(iter(reader.snapshots)).results
    pending = []

    def fail(*args):
        raise OSError("confirmation unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(writer, "_finish_save", fail)
        for calc in list(calculations.values())[:9]:
            with pytest.raises(DatabasePersistenceError) as error:
                calc.run(source, mode="refresh")
            pending.append(error.value.result_ref)

    assert len(results) == 3
    statements, connections = [], []
    event.listen(reader._engine, "checkout", lambda conn, *_: connections.append(conn))

    @event.listens_for(reader._engine, "after_cursor_execute")
    def publish_during_listing(conn, cursor, statement, *args):
        if statement.lstrip().startswith("SELECT"):
            statements.append(statement)
            if len(statements) == 1:
                writer.recover(pending[0])

    listing = repr(results)
    assert listing.startswith("<3 results")
    assert all(ref.version_id not in listing for ref in pending)
    assert all(ref.version_id in listing for ref in list(refs.values())[9:])
    assert len(connections) == 1
    assert len(statements) <= 7
    assert all("record_json" not in sql for sql in statements)
    assert len(results) == 4
    assert pending[0].version_id in repr(results)
    # Each count query can run with one key, even while publishers are pending.
    limit_binds(reader, 1)
    assert len(results) == 4


def test_grouped_members_keep_only_their_parents_and_unpinned_children(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with pe.Database(tmp_path / "db") as db:
        snap = db.register(sim, simulation="box", snapshot="99")
        direct = snap.members.register("dm")
        outputs = {}
        for i in range(8):
            shift = ShiftPosTo(np.array([float(i), 0.0, 0.0]))
            outputs[f"mass_{i}"] = ParamSum("mass").transform(shift).filter(FamilyFilter("dm"))
        Pipeline(outputs).run(snap)
        grouped = snap.members["dm"]
        assert len(grouped.origins) == 9  # direct plus eight transformed origins exceed the bind limit
        assert len(db.runs) == 1
        pinned = direct.members.register(MassBelow())
        unpinned = grouped.members.register(MassBelow())
        # Same parent input, but a filter outside this group.
        other = snap.members.register(MassBelow(5))
        assert other.input_id == direct.input_id
        other.members.register(MassBelow())
        limit_binds(db, 8)
        found = grouped.members[MassBelow()]
        assert [o.id for o in found.origins] == sorted([pinned.origin.id, unpinned.origin.id])


def test_recovery_publishes_large_staged_membership_in_one_transaction(tmp_path, monkeypatch):
    sim = pynbody.new(dm=20)
    sim._filename = str(tmp_path / "virtual")
    sim["mass"] = np.arange(20.0)
    sim["mass"].units = "Msol"
    calc = Pipeline({f"m{i}": ParamSum("mass").filter(MassBelow(i)) for i in range(1, 21)})
    with pe.Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="99", loader="virtual")
        db.bind_loader("virtual", lambda _: sim)

        def fail(*args):
            raise OSError("confirmation unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(db, "_finish_save", fail)
            with pytest.raises(DatabasePersistenceError) as error:
                calc.run(obj)
        assert len(obj.selections) == 0
        limit_binds(db, 16)
        db.recover(error.value.result_ref)
        assert len(obj.selections) == len(obj.members.where()) == 20
