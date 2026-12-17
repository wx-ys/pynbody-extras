"""Check the work behind the SQLite timings without imposing a speed threshold."""

import json
import sqlite3
import sys
from contextlib import closing
from statistics import median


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
