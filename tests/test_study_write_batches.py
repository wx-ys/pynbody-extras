"""Observe the real write boundaries, including failures after the payload is durable."""

from contextlib import contextmanager
from typing import get_type_hints

import pytest
from sqlalchemy import event, select
from test_database import CountMass, write_snapshot

from pynbodyext import Database
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.database.models import ResultSummary
from pynbodyext.orm import AnalysisRepository
from pynbodyext.orm.models import Recipe, Run
from pynbodyext.properties import ParamSum


def test_finish_run_annotations_resolve_at_runtime():
    assert get_type_hints(AnalysisRepository.finish_run)["return"] is Run


@contextmanager
def changed_transactions(db):
    starts = {}
    commits = []

    def begin(conn):
        starts[conn] = conn.connection.driver_connection.total_changes

    def commit(conn):
        delta = conn.connection.driver_connection.total_changes - starts[conn]
        if delta:
            commits.append(delta)

    event.listen(db._engine, "begin", begin)
    event.listen(db._engine, "commit", commit)
    try:
        yield commits
    finally:
        event.remove(db._engine, "commit", commit)
        event.remove(db._engine, "begin", begin)


def test_study_registers_selected_recipes_with_first_run_and_commits_only_attempted_cells(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:
        obj = db.register(sim, simulation="box", snapshot="a")
        study = db.study(objects=[obj], calculations={"one": CountMass(), "two": CountMass(2), "skip": CountMass(3)})
        selected = [cell.selector for cell in study.plan()[:2]]
        seen = []

        def load(path):
            with Database(db.path, read_only=True) as reader, reader._repo.session() as session:
                seen.append((len(session.scalars(select(Recipe)).all()), [r.status for r in reader.runs]))
            return sim

        db.bind_loader("default", load)
        with changed_transactions(db) as writes:
            report = study.run(cells=selected)
        assert seen == [(2, ["running"]), (2, ["succeeded", "running"])]
        assert report.cell(obj, "skip").status == "not_run"
        assert len(writes) == 10  # start, intent, receipt, payload and confirmation per cell
        with changed_transactions(db) as hits:
            cached = study.run(cells=selected)
        assert len(hits) == 4  # start with pinned receipt, then confirmation
        assert len(seen) == 2
        for key in ("one", "two"):
            assert report.cell(obj, key).ref == cached.cell(obj, key).ref
            assert cached.cell(obj, key).from_store


def test_fresh_input_and_its_recipe_share_the_run_transaction(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db, changed_transactions(db) as writes:
        ref = ParamSum("mass").run(sim, database=db).store_ref
        assert len(writes) == 5
        assert db.runs[0].status == "succeeded"
        assert db.fetch(ref).value == 10


def test_confirmation_failure_rolls_back_run_link_until_recovery(tmp_path):
    sim = write_snapshot(tmp_path / "snap")
    with Database(tmp_path / "db") as db:

        def fail(conn, cursor, statement, *_):
            if statement.startswith(f"INSERT INTO {ResultSummary.__tablename__}"):
                raise RuntimeError("stop final publication")

        event.listen(db._engine, "before_cursor_execute", fail)
        with pytest.raises(DatabasePersistenceError) as err:
            ParamSum("mass").run(sim, database=db)
        event.remove(db._engine, "before_cursor_execute", fail)
        ref = err.value.result_ref
        assert db.runs[0].status == "running"
        assert db.runs[0].result_link is None
        db.recover(ref)
        db.recover(ref)
        assert db.runs[0].status == "succeeded"
        assert db.versions(ref) == [ref]
