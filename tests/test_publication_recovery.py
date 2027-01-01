"""A version can have many readers. Each interrupted invocation owns its completion."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import pytest
from sqlalchemy import event, select
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext.database import DatabasePersistenceError, StudyPersistenceError
from pynbodyext.database.models import SaveOperation
from pynbodyext.properties import ParamSum


@pytest.fixture
def pair(tmp_path):
    sim = write_snapshot(tmp_path / "snapshot")
    path = tmp_path / "db.sqlite"
    with pe.Database(path) as writer, pe.Database(path) as reader:
        yield sim, writer, reader


def interrupted(db, operation):
    with patch.object(db, "_finish_save", side_effect=OSError("lost confirmation")):
        with pytest.raises(DatabasePersistenceError) as failure:
            operation()
    return failure.value


def incomplete(db):
    with db._repo.session() as session:
        return {
            op.id: op.run_id
            for op in session.scalars(select(SaveOperation).where(SaveOperation.completed.is_(False)))
        }


def test_original_pin_cannot_publish_in_flight_or_later_reuses(pair):
    sim, db, reader = pair
    calc = ParamSum("mass")
    pin = calc.run(sim, database=db).store_ref

    def during_reuse(operation_id):
        reader.recover(pin)
        assert operation_id in incomplete(reader)
        raise OSError("interrupted reuse")

    with patch.object(db, "_finish_save", during_reuse):
        with pytest.raises(DatabasePersistenceError) as first:
            calc.run(sim, database=db)
    assert isinstance(first.value.__cause__, OSError)
    second = interrupted(db, lambda: calc.run(sim, database=db))
    assert first.value.result_ref == second.result_ref == pin
    pending = incomplete(reader)
    assert pending.keys() == {first.value.operation_id, second.operation_id}
    reader.recover(pin, operation_id=second.operation_id)
    assert incomplete(db) == {first.value.operation_id: pending[first.value.operation_id]}
    assert db._repo.get_run(pending[second.operation_id]).reused
    assert db._repo.get_run(pending[first.value.operation_id]).status == "running"
    reader.recover(pin, operation_id=first.value.operation_id)
    assert not incomplete(db)
    assert db.versions(pin) == [pin]

    writes = []

    def watch(conn, cursor, stmt, params, context, many):
        if stmt.lstrip().split()[0].upper() in {"INSERT", "UPDATE", "DELETE"}:
            writes.append(stmt)

    event.listen(reader._engine, "before_cursor_execute", watch)
    try:
        reader.recover(pin, operation_id=first.value.operation_id)
        with patch.object(reader._store, "_get_version", wraps=reader._store._get_version) as read:
            reader.recover(pin)
            read.assert_called_once_with(pin.version_id)
    finally:
        event.remove(reader._engine, "before_cursor_execute", watch)
    assert not writes
    assert db.describe(pin)["producer_operation_id"] not in pending


def test_newer_version_cannot_complete_old_operation(pair):
    sim, db, reader = pair
    calc = ParamSum("mass")
    old = interrupted(db, lambda: calc.run(sim, database=db))
    sim["mass"] *= 2
    new = calc.run(sim, database=db, mode="refresh").store_ref
    pending = incomplete(reader)
    with pytest.raises(ValueError, match="receipt"):
        reader.recover(new, operation_id=old.operation_id)
    with pytest.raises(KeyError):
        reader.recover(old.result_ref, operation_id="absent")
    assert pending == incomplete(db)
    assert db._repo.get_run(pending[old.operation_id]).status == "running"
    reader.recover(old.result_ref, operation_id=old.operation_id)
    assert not incomplete(db)
    assert calc.run(sim, database=db).store_ref == new
    assert reader.fetch(old.result_ref).value == 10


def test_two_writers_recover_one_manual_save(pair):
    sim, db, reader = pair
    failure = interrupted(db, lambda: ParamSum("mass").run(sim).save(db, name="mass"))
    pin = failure.result_ref
    start = Barrier(2)

    def recover(connection):
        start.wait(timeout=15)
        connection.recover(pin, operation_id=failure.operation_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(recover, (db, reader)))
    assert not incomplete(db)
    assert db.versions(pin) == [pin]
    assert next(iter(db.snapshots)).results["mass"].store_ref == pin


def test_incomplete_study_hit_exposes_its_own_operation(pair):
    sim, db, reader = pair
    calc = ParamSum("mass")
    pin = calc.run(sim, database=db).store_ref
    study = db.study(objects=[next(iter(db.snapshots))], calculations={"mass": calc})
    with patch.object(db, "_finish_save", side_effect=OSError("lost confirmation")):
        with pytest.raises(StudyPersistenceError) as caught:
            study.run()
    error = caught.value
    assert error.result_ref == pin
    assert incomplete(reader) == {error.operation_id: error.run_id}
    reader.recover(error.result_ref, operation_id=error.operation_id)
    assert not incomplete(reader)
    assert db._repo.get_run(error.run_id).reused is True


def test_pending_pins_are_inspectable_but_cannot_be_saved_or_named(pair, tmp_path):
    sim, db, reader = pair
    result = ParamSum("mass").run(sim)
    failure = interrupted(db, lambda: result.save(db))
    pin = failure.result_ref
    pending = reader.fetch(pin)
    assert pending.value == 10 and pending.publication_pending
    assert result.publication_pending
    with pe.Database(tmp_path / "other") as other:
        for value in (result, pending):
            for destination in (db, other):
                with pytest.raises(ValueError, match="pending"):
                    value.save(destination)
        assert not list(other.snapshots)
    with pytest.raises(ValueError, match="pending|confirmed"):
        reader.bind_alias(pin, name="unconfirmed")
    assert list(incomplete(reader)) == [failure.operation_id]
    reader.recover(pin)
    assert not db.fetch(pin).publication_pending
    assert db.versions(pin) == [pin]


def test_bind_alias_only_names_a_confirmed_recipe(pair):
    sim, db, reader = pair
    calc = ParamSum("mass")
    pin = calc.run(sim, database=db).store_ref
    other = ParamSum("x").run(sim, database=db).store_ref
    reader.bind_alias(pin, name="total")
    reader.bind_alias(pin, name="total")
    with pytest.raises(ValueError, match="alias"):
        reader.bind_alias(other, name="total")
    assert len(db.runs) == 2 and db.versions(pin) == [pin]
    sim["mass"] *= 2
    new = calc.run(sim, database=db, mode="refresh").store_ref
    snap = next(iter(reader.snapshots))
    assert snap.results["total"].store_ref == new


def test_alias_cannot_strand_another_publication(pair):
    sim, db, reader = pair
    first = ParamSum("x").run(sim, database=db).store_ref
    unconfirmed = interrupted(db, lambda: ParamSum("mass").run(sim).save(db, name="measure"))
    with pytest.raises(ValueError, match="alias"):
        reader.bind_alias(first, name="measure")
    with pytest.raises(ValueError, match="alias"):
        ParamSum("x").run(sim).save(reader, name="measure")
    assert reader.versions(first) == [first]
    db.recover(unconfirmed.result_ref, operation_id=unconfirmed.operation_id)
    assert next(iter(reader.snapshots)).results["measure"].store_ref == unconfirmed.result_ref


def test_alias_claim_rechecked_before_durable_receipt(pair):
    sim, db, reader = pair
    old = ParamSum("x").run(sim, database=db).store_ref
    put = db._store._put

    def intercept(record):
        reader.bind_alias(old, name="total")
        return put(record)

    with patch.object(db._store, "_put", intercept), pytest.raises(ValueError, match="alias"):
        ParamSum("mass").run(sim).save(db, name="total")
    assert next(iter(reader.snapshots)).results["total"].store_ref == old
    assert len(reader._store.list_refs()) == 1
