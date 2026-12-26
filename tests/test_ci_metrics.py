"""The opt-in CI observer records work without changing pytest results."""

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sa = pytest.importorskip("sqlalchemy")


def test_ci_metrics_include_fixture_work_and_preserve_failure(tmp_path):
    (tmp_path / "test_probe.py").write_text(
        """import pytest
from sqlalchemy import create_engine

@pytest.fixture
def db():
    with create_engine("sqlite://").connect() as conn:
        conn.exec_driver_sql("BEGIN IMMEDIATE")
        conn.exec_driver_sql("CREATE TABLE private_name (x TEXT)")
        conn.exec_driver_sql("INSERT INTO private_name VALUES (?)", [("private_data",), ("other",)])
        conn.commit()
        yield conn
        conn.exec_driver_sql("DELETE FROM private_name")
        conn.rollback()

def test_query(db):
    assert db.exec_driver_sql("  select count(*) FROM private_name").scalar_one() == 2
    db.commit()  # SQLAlchemy bookkeeping only, no open SQLite transaction.

def test_failure():
    raise RuntimeError("expected failure")
""",
        encoding="utf-8",
    )
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "scripts.ci_metrics", "--ci-metrics=metrics.json", "-q"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        text=True,
        capture_output=True,
        check=False,
    )
    assert run.returncode == 1 and "expected failure" in run.stdout, run.stdout + run.stderr
    assert "ci-metrics tests=2" in run.stdout
    raw = (tmp_path / "metrics.json").read_text(encoding="utf-8")
    assert "private_name" not in raw and "private_data" not in raw
    report = json.loads(raw)
    assert report["tests"]["test_probe.py::test_failure"]["outcomes"]["call"] == "failed"
    counts = {"select": 1, "dml": 2, "create": 1, "begin_immediate": 1, "commit": 1}
    assert report["tests"]["test_probe.py::test_query"]["sqlite"] == counts
    assert report["tests"]["test_probe.py::test_failure"]["sqlite"] == {}
    assert report["totals"]["sqlite"] == counts
    assert report["totals"]["file_sqlite"] == {}
    for phase in ("setup", "call", "teardown"):
        durations = [test["seconds"][phase] for test in report["tests"].values()]
        assert min(durations) >= 0
        assert report["totals"]["seconds"][phase] == pytest.approx(sum(durations))


def test_observer_never_reconnects_an_invalidated_connection(tmp_path):
    from scripts.ci_metrics import Metrics

    observer = Metrics(tmp_path / "metrics.json")
    observer.pytest_runtest_logstart("probe")
    with sa.create_engine("sqlite://").connect() as conn:
        conn.invalidate()
        observer.on_commit(conn)
        assert conn.invalidated
    observer.on_commit(conn)


@pytest.fixture
def observed_file(tmp_path):
    from sqlalchemy.dialects.sqlite import dialect

    from scripts.ci_metrics import Metrics

    observer = Metrics(tmp_path / "metrics.json")
    # Isolate this probe even when an outer pytest process also observes every engine.
    path = str(tmp_path / "db")
    params = {}
    observer.on_connect(dialect(dbapi=sqlite3.dbapi2), None, [path], params)
    engine = sa.create_engine(f"sqlite:///{path}", connect_args=params)
    try:
        yield observer, engine
    finally:
        engine.dispose()


def test_driver_counts_only_successful_commits_with_file_row_changes(observed_file):
    observer, engine = observed_file
    try:
        observer.pytest_runtest_logstart("prepare")
        with engine.begin() as conn:
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
            conn.exec_driver_sql("BEGIN")
            conn.exec_driver_sql("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
            conn.exec_driver_sql("CREATE TABLE child (id REFERENCES parent DEFERRABLE INITIALLY DEFERRED)")
        observer.pytest_runtest_logfinish()
        observer.pytest_runtest_logstart("writes")
        with engine.connect() as conn:
            conn.exec_driver_sql("INSERT INTO parent VALUES (?)", [(1,), (2,)])
            conn.exec_driver_sql("INSERT INTO parent VALUES (3)")
            conn.commit()
            conn.exec_driver_sql("DELETE FROM parent")
            conn.rollback()
            conn.exec_driver_sql("INSERT OR IGNORE INTO parent VALUES (1)")
            conn.commit()
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            conn.exec_driver_sql("SELECT id FROM parent").all()
            conn.commit()
            conn.exec_driver_sql("INSERT INTO child VALUES (99)")
            with pytest.raises(sa.exc.IntegrityError):
                conn.commit()
    finally:
        observer.pytest_runtest_logfinish()
    observer.pytest_sessionfinish()
    report = json.loads(observer.output.read_text(encoding="utf-8"))
    prepare, writes = (report["tests"][name]["file_sqlite"] for name in ("prepare", "writes"))
    assert prepare.get("changed_commits", 0) == 0
    assert writes["changed_commits"] == report["totals"]["file_sqlite"]["changed_commits"] == 1
    for key in ("execute_ns", "commit_ns"):
        assert min(prepare[key], writes[key]) > 0
        assert prepare[key] + writes[key] == report["totals"]["file_sqlite"][key]


def test_savepoint_rollback_counts_only_changes_surviving_the_outer_commit(observed_file):
    observer, engine = observed_file
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.exec_driver_sql("CREATE TRIGGER reject AFTER INSERT ON t WHEN NEW.id=2 BEGIN SELECT RAISE(FAIL,'no'); END")
    for accepted in (0, 1):
        observer.pytest_runtest_logstart(str(accepted))
        with engine.begin() as conn:
            conn.exec_driver_sql("BEGIN IMMEDIATE")
            if accepted:
                conn.exec_driver_sql("INSERT INTO t VALUES (1)")
            for _ in range(2):
                with pytest.raises(sa.exc.IntegrityError), conn.begin_nested():
                    conn.exec_driver_sql("INSERT INTO t VALUES (2)")
            assert conn.exec_driver_sql("SELECT count(*) FROM t").scalar_one() == accepted
        observer.pytest_runtest_logfinish()
        assert observer.tests[str(accepted)]["file_sqlite"]["changed_commits"] == accepted


def test_driver_observer_preserves_custom_factory_and_skips_memory(tmp_path):
    from scripts.ci_metrics import Metrics

    class CustomConnection(sqlite3.Connection):
        pass

    observer = Metrics(tmp_path / "metrics.json")
    observer.pytest_runtest_logstart("probe")
    for url, args in (
        ("sqlite://", {}),
        ("sqlite:///file:probe?mode=memory&cache=shared&uri=true", {}),
        (f"sqlite:///{tmp_path / 'db'}", {"factory": CustomConnection}),
    ):
        engine = sa.create_engine(url, connect_args=args)
        sa.event.listen(engine, "do_connect", observer.on_connect)
        try:
            with engine.begin() as conn:
                assert type(conn.connection.driver_connection) is args.get("factory", sqlite3.Connection)
                conn.exec_driver_sql("CREATE TABLE t (id INTEGER PRIMARY KEY)")
                conn.exec_driver_sql("INSERT INTO t VALUES (1)")
        finally:
            engine.dispose()
    assert not observer.tests["probe"]["file_sqlite"]
