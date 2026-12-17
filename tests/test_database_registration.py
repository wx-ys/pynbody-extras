"""A complete registration is a validated read, including the exact selection."""

import json
from dataclasses import replace

import pytest
from sqlalchemy import event, select
from test_database import write_snapshot

from pynbodyext import Database
from pynbodyext.core.calculate.runtime.persistence import capture_input
from pynbodyext.database.models import InputInfo
from pynbodyext.orm.models import DataLocation, DataObject, Selection
from pynbodyext.properties import ParamSum


@pytest.mark.parametrize("view", [False, True])
def test_repeat_registration_checks_replay_without_writing_or_reloading_locations(tmp_path, view):
    sim = write_snapshot(tmp_path / "snap")
    desc = capture_input(sim[[3, 0, 3]] if view else sim)
    with Database(tmp_path / "db") as db:
        original = db._record_input(desc)
        statements = []

        @event.listens_for(db._engine, "before_cursor_execute")
        def trace(conn, cursor, statement, *_):
            statements.append(statement.strip().upper())

        assert db._record_input(desc).id == original.id
        assert not any(s.startswith(("BEGIN IMMEDIATE", "INSERT", "UPDATE", "DELETE")) for s in statements)
        assert sum(s.startswith("SELECT") for s in statements) <= (5 if view else 2)
        with pytest.raises(ValueError, match="description"):
            db._record_input(replace(desc, root_count=desc.root_count + 1))


def test_invalid_description_cannot_leave_partial_metadata_or_an_extra_location(tmp_path, monkeypatch):
    sim = write_snapshot(tmp_path / "snap")
    desc = capture_input(sim)
    with Database(tmp_path / "db") as db:

        def fail(*args, **kwargs):
            raise RuntimeError("description unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(db, "_store_description", fail)
            with pytest.raises(RuntimeError, match="unavailable"):
                db._record_input(desc)
        with db._repo.session() as session:
            assert session.scalar(select(DataObject)) is None
            assert session.scalar(select(DataLocation)) is None
        snap = db.register(sim, simulation="box", snapshot="1")
        logical = snap._exact_description()
        alias = replace(logical, location=str(tmp_path / "alias"))
        with pytest.raises(ValueError, match="description"):
            db._record_input(replace(alias, root_count=5))
        assert len(db._repo.get_input(snap.input_id).locations) == 1
        assert db._record_input(alias).id == snap.input_id
        assert len(db._repo.get_input(snap.input_id).locations) == 2


def test_database_completes_existing_orm_registration_and_rechecks_stored_facts(tmp_path):
    desc = capture_input(write_snapshot(tmp_path / "snap"))
    with Database(tmp_path / "db") as db:
        data = db._repo.register_input(desc.signature, location=desc.location)
        assert db._record_input(desc).id == data.id
        with db._repo.session() as session, session.begin():
            info = session.get(InputInfo, data.id)
            assert info is not None
            info.description = json.dumps({**json.loads(info.description), "root_count": 5})
        with pytest.raises(ValueError, match="description"):
            db._record_input(desc)


def test_recovery_validates_the_snapshot_once_without_loading_all_locations(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:
        ref = ParamSum("mass").run(sim).save(db)
        reads = []

        @event.listens_for(db._engine, "before_cursor_execute")
        def trace(conn, cursor, statement, *_):
            if statement.startswith("SELECT"):
                reads.append(statement)

        db.recover(ref)
        assert sum(f"FROM {DataObject.__tablename__}" in sql for sql in reads) == 1
        assert all(DataLocation.__tablename__ not in sql for sql in reads)


@pytest.mark.parametrize("new_location", [False, True])
def test_repeated_selection_checks_the_actual_index_block_before_saving(tmp_path, new_location):
    sim = write_snapshot(tmp_path / "snap")
    desc = capture_input(sim[[2, 1, 2]])
    with Database(tmp_path / "db") as db:
        db._record_input(desc)
        with db._repo.session() as session, session.begin():
            session.scalars(select(Selection)).one().expected_count += 1
        if new_location:
            desc = replace(desc, location=str(tmp_path / "replica"))
        with pytest.raises(ValueError, match="selection descriptor"):
            db._record_input(desc)
