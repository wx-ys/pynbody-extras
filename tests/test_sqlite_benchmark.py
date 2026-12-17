"""Check the work behind the SQLite timings without imposing a speed threshold."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from statistics import median

import pytest


def test_sqlite_benchmark_alternates_transaction_counts_and_excludes_warmup(tmp_path, monkeypatch, capsys):
    from scripts import benchmark_sqlite

    # Exercise actual transactions in memory so pytest need not repeat the CI disk benchmark.
    connect = sqlite3.connect
    traces = []

    def trace(target):
        sql = []
        traces.append((target, sql))
        db = connect(":memory:")
        db.set_trace_callback(sql.append)
        return db

    output = tmp_path / "timings.json"
    monkeypatch.setattr(benchmark_sqlite, "JOURNALS", {"file": "memory", "memory": "memory"})
    monkeypatch.setattr(sqlite3, "connect", trace)
    monkeypatch.setattr(sys, "argv", ["benchmark_sqlite.py", "--output", str(output)])
    benchmark_sqlite.main()
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["sqlite"] == sqlite3.sqlite_version
    assert data["python"] and data["platform"]
    assert data["rows"] == 120
    assert len({target for target, _ in traces if target != ":memory:"}) == 18
    log = capsys.readouterr().out
    for mode in ("file", "memory"):
        sqls = [sql for target, sql in traces if (target == ":memory:") == (mode == "memory")]
        assert [sql.count("COMMIT") for sql in sqls] == [120, 12, 1, 1, 12, 120] * 3
        assert all(sum(stmt.startswith("INSERT") for stmt in sql) == 120 for sql in sqls)
        result = data["modes"][mode]
        assert result["journal_mode"] == "memory"
        assert f"sqlite-benchmark mode={mode} " in log
        for count in ("120", "12", "1"):
            samples = result["samples_ms"][count]
            assert len(samples) == 5 and min(samples) >= 0
            assert result["median_ms"][count] == median(samples)
            assert f"tx{count}_ms={median(samples):.3f}" in log


def test_sqlite_benchmark_keeps_file_defaults_and_commits_all_rows(tmp_path):
    from scripts import benchmark_sqlite

    path = tmp_path / "sample.sqlite"
    duration, settings = benchmark_sqlite._sample(path, 1)
    assert duration >= 0
    with closing(sqlite3.connect(path)) as db:
        for name in ("journal_mode", "synchronous"):
            assert settings[name] == db.execute(f"PRAGMA {name}").fetchone()[0]
        assert db.execute("SELECT count(*) FROM entries").fetchone() == (120,)


def test_file_modes_share_full_sync_and_time_wal_checkpoint_separately(tmp_path, monkeypatch):
    from scripts import benchmark_sqlite

    monkeypatch.setattr(benchmark_sqlite, "TRANSACTIONS", (1,))
    monkeypatch.setattr(benchmark_sqlite, "REPETITIONS", 2)
    output = tmp_path / "timings.json"
    monkeypatch.setattr(sys, "argv", ["benchmark_sqlite.py", "--output", str(output)])
    benchmark_sqlite.main()
    modes = json.loads(output.read_text(encoding="utf-8"))["modes"]
    for mode, journal in (("file", "delete"), ("wal", "wal")):
        assert modes[mode]["journal_mode"] == journal
        assert modes[mode]["synchronous"] == 2
        assert len(modes[mode]["samples_ms"]["1"]) == 2
    checkpoints = modes["wal"]["checkpoint_samples_ms"]["1"]
    assert len(checkpoints) == 2 and min(checkpoints) >= 0
    assert modes["wal"]["checkpoint_median_ms"]["1"] == median(checkpoints)
    assert "checkpoint_samples_ms" not in modes["file"]


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_journal_recovers_only_committed_rows_after_abrupt_process_exit(tmp_path, journal):
    path = tmp_path / "interrupted.sqlite"
    child = """
import os, sqlite3, sys
from benchmark_sqlite import _configure_file

db = sqlite3.connect(sys.argv[1])
_configure_file(db, sys.argv[2])
db.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value BLOB)")
db.execute("INSERT INTO test VALUES (1, 'saved')")
db.commit()
db.execute("PRAGMA cache_size=5")
db.execute("UPDATE test SET value='pending'")
db.executemany("INSERT INTO test(value) VALUES (zeroblob(4096))", [()] * 32)
assert db.in_transaction
os._exit(17)
"""
    proc = subprocess.run(
        [sys.executable, "-S", "-c", child, str(path), journal],
        cwd=Path(__file__).resolve().parents[1] / "scripts",
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 17, proc.stderr
    assert Path(f"{path}-{'journal' if journal == 'delete' else 'wal'}").is_file()
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("SELECT * FROM test").fetchall() == [(1, "saved")]
