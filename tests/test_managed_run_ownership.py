"""Shared stores must not let one repository publish another invocation."""

import json
import time
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import select
from test_database import write_snapshot

import pynbodyext as pe
from pynbodyext import orm
from pynbodyext.calculate.store import RESULT_STORE_SCHEMA
from pynbodyext.database import DatabasePersistenceError
from pynbodyext.database.models import SaveOperation
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore


@pytest.fixture
def shared(tmp_path):
    sim = write_snapshot(tmp_path / "particles")
    path = tmp_path / "shared.sqlite"
    url = f"sqlite:///{path.as_posix()}"
    with pe.Database(path) as db:
        store = SQLAlchemyResultStore(url, create=False)
        repo = orm.AnalysisRepository(url, stores={"default": store}, create=False, allow_path_inputs=True)
        try:
            yield sim, db, repo
        finally:
            repo.engine.dispose()
            store.engine.dispose()


def interrupt(sim, db, repo):
    with patch.object(db, "_finish_save", side_effect=OSError("interrupted")):
        with pytest.raises(DatabasePersistenceError) as error:
            ParamSum("mass").run(sim, database=db)
    (run,) = repo.runs(status="running")
    return run, error.value.result_ref


def assert_running(repo, run):
    current = repo.get_run(run.id)
    assert current.status == "running" and current.finished_at is None
    assert current.result_link is None and current.reused is None


@pytest.mark.parametrize("choice", ["same", "fresh", "reused", "other", "failure"])
def test_independent_repository_cannot_take_over_managed_run(shared, choice):
    sim, db, repo = shared
    run, ref = interrupt(sim, db, repo)
    sim["mass"] *= 2
    other = ParamSum("mass").run(sim, database=db, mode="refresh").store_ref
    assert other.cache_key == ref.cache_key and other.version_id != ref.version_id
    with pytest.raises(ValueError, match="managed"):
        if choice == "failure":
            repo.fail_run(run.id, RuntimeError("unrelated failure"))
        elif choice == "other":
            repo.finish_run(run.id, other, reused=False)
        else:
            repo.finish_run(run.id, ref, reused={"same": None, "fresh": False, "reused": True}[choice])
    assert_running(repo, run)
    db.recover(ref)
    assert repo.get_run(run.id).reused is False
    assert float(repo.fetch_result(run.id).value) == 10
    assert float(db.fetch(other).value) == 20
    assert not repo.audit()


def test_managed_from_creation_before_any_save_operation(shared, monkeypatch):
    sim, db, repo = shared
    calc = ParamSum("mass")
    previous = calc.run(sim, database=db).store_ref
    save = db.save_result

    def intercept(result, *, _run_id, **kwargs):
        run = repo.get_run(_run_id)
        assert run.execution_context["managed_by"] == "database"
        with repo.session() as session:
            assert session.scalar(select(SaveOperation.id).where(SaveOperation.run_id == run.id)) is None
        with pytest.raises(ValueError, match="managed"):
            repo.finish_run(run.id, previous, reused=True)
        with pytest.raises(ValueError, match="managed"):
            repo.fail_run(run.id, OSError("not the owner"))
        assert_running(repo, run)
        return save(result, _run_id=_run_id, **kwargs)

    monkeypatch.setattr(db, "save_result", intercept)
    fresh = calc.run(sim, database=db, mode="refresh").store_ref
    assert fresh != previous and not repo.audit()


def test_existing_save_protects_legacy_run_without_marker(shared):
    sim, db, repo = shared
    run, ref = interrupt(sim, db, repo)
    context = run.execution_context
    context.pop("managed_by", None)
    with repo.session() as session, session.begin():
        session.get(orm.Run, run.id)._execution_context_json = json.dumps(context)
    with pytest.raises(ValueError, match="managed"):
        repo.fail_run(run.id, RuntimeError("not the owner"))
    with pytest.raises(ValueError, match="managed"):
        repo.finish_run(run.id, ref, reused=False)
    assert_running(repo, run)
    db.recover(ref)
    assert repo.fetch_result(run.id).store_ref == ref


def test_ordinary_run_can_link_only_after_confirmation(shared):
    sim, db, repo = shared
    run, ref = interrupt(sim, db, repo)
    ordinary = repo.begin_run(run.input_id, run.recipe_hash, store_name="default")
    assert "managed_by" not in ordinary.execution_context
    with pytest.raises(ValueError, match="pending"):
        repo.finish_run(ordinary.id, ref, reused=True)
    assert_running(repo, ordinary)
    db.recover(ref)
    assert repo.finish_run(ordinary.id, ref, reused=True).status == "succeeded"
    assert repo.fetch_result(ordinary.id).store_ref == ref
    assert not repo.audit()


def test_publication_requires_exact_operation_and_bound_owner(shared):
    sim, db, repo = shared
    run, ref = interrupt(sim, db, repo)
    other = ParamSum("mass").run(sim, database=db, mode="refresh").store_ref
    with repo.session() as session:
        own = session.scalar(select(SaveOperation.id).where(SaveOperation.run_id == run.id))
        foreign = session.scalar(select(SaveOperation.id).where(SaveOperation.run_id != run.id))
    publish = Mock()
    with pytest.raises(ValueError, match="owning Database"):
        repo.finish_run(run.id, ref, reused=False, _operation_id=own, _publish=publish)
    with pytest.raises(ValueError, match="owning Database"):
        repo.fail_run(run.id, RuntimeError("unrelated"), _database_managed=True)
    with pytest.raises(ValueError, match="recovery"):
        db._repo.fail_run(run.id, RuntimeError("receipt already committed"), _database_managed=True)
    for operation, receipt, reused in [
        (own, ref, None),
        (own, ref, True),
        (own, other, False),
        (foreign, other, False),
        ("missing", ref, False),
    ]:
        with pytest.raises(ValueError, match="operation"):
            db._repo.finish_run(run.id, receipt, reused=reused, _operation_id=operation, _publish=publish)
        assert_running(repo, run)
    publish.assert_not_called()
    db.recover(ref)
    assert repo.fetch_result(run.id).store_ref == ref


def test_audit_reports_legacy_success_before_publication(shared):
    sim, db, repo = shared
    run, ref = interrupt(sim, db, repo)
    # Recreate the pre-guard metadata conflict, even when the receipt itself exists.
    with repo.session() as session, session.begin():
        legacy = session.get(orm.Run, run.id)
        legacy.status = "succeeded"
        legacy.finished_at = time.time()
        legacy.reused = False
        session.add(orm.ResultLink(run_id=run.id, ref_json=ref.to_json(), store_schema=RESULT_STORE_SCHEMA))
    assert [(issue.run_id, issue.code) for issue in repo.audit()] == [(run.id, "pending_publication")]
    db.recover(ref)
    assert not repo.audit()
