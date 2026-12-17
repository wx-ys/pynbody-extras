"""The opt-in CI observer records work without changing pytest results."""

import json
import os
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
    counts = {"select": 1, "dml": 2, "create": 1, "begin_immediate": 1, "commit": 1}
    assert report["tests"]["test_probe.py::test_query"]["sqlite"] == counts
    assert report["tests"]["test_probe.py::test_failure"]["sqlite"] == {}
    assert report["totals"]["sqlite"] == counts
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
