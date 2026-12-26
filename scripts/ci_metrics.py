"""Opt-in pytest timings and SQLite operation counts for the current process.

Use `python -m pytest -p scripts.ci_metrics --ci-metrics=metrics.json`.
Count successful SQLAlchemy cursor executions, including one per executemany,
and commit events with a live SQLite transaction. A commit event precedes the
driver call and does not imply a disk write.

For standard file-backed pysqlite engines, also time cursor execute/executemany
and active driver commits, including time spent waiting or failing. Count a
successful commit() with a positive total_changes delta as one row-changing
transaction. This covers the project's explicit transaction boundaries. It
does not measure fetches, implicit autocommits or individual disk flushes.
"""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Lock
from time import perf_counter_ns


def pytest_addoption(parser):
    parser.addoption("--ci-metrics", type=Path, metavar="PATH", help="Write test timings and SQLite counts as JSON")


def pytest_configure(config):
    output = config.getoption("ci_metrics")
    if output is None:
        return

    from sqlalchemy import Engine, event

    observer = Metrics(output)
    config.pluginmanager.register(observer)
    for name, callback in (
        ("do_connect", observer.on_connect),
        ("after_cursor_execute", observer.on_sql),
        ("commit", observer.on_commit),
    ):
        event.listen(Engine, name, callback)
        config.add_cleanup(partial(event.remove, Engine, name, callback))


class _FileCursor(sqlite3.Cursor):
    connection: "_FileConnection"

    def _timed(self, operation, *args):
        db = self.connection
        if not db.in_transaction:
            db.start_changes = db.total_changes
            db.savepoints.clear()
        start = perf_counter_ns()
        try:
            return operation(*args)
        finally:
            db.record("execute_ns", perf_counter_ns() - start)

    def execute(self, *args):
        result = self._timed(super().execute, *args)
        sql = args[0]
        if sql.startswith(("SAVEPOINT ", "ROLLBACK TO SAVEPOINT ", "RELEASE SAVEPOINT ")):
            # SQLite total_changes includes discarded writes. Remember how much
            # work preceded each SQLAlchemy savepoint, even on repeated retries.
            db = self.connection
            name = sql.rsplit(" ", 1)[-1]
            if sql.startswith("SAVEPOINT "):
                db.savepoints[name] = db.total_changes - db.start_changes
            elif sql.startswith("RELEASE "):
                db.savepoints.pop(name, None)
            elif name in db.savepoints:
                db.start_changes = db.total_changes - db.savepoints[name]
        return result

    def executemany(self, *args):
        return self._timed(super().executemany, *args)


class _FileConnection(sqlite3.Connection):
    def __init__(self, *args, record, **kwargs):
        super().__init__(*args, **kwargs)
        self.record = record
        self.start_changes = self.total_changes
        self.savepoints: dict[str, int] = {}

    def cursor(self, factory=_FileCursor):
        return super().cursor(factory)

    def rollback(self):
        super().rollback()
        self.start_changes = self.total_changes
        self.savepoints.clear()

    def commit(self):
        if not self.in_transaction:
            return super().commit()
        start = perf_counter_ns()
        try:
            super().commit()
        finally:
            self.record("commit_ns", perf_counter_ns() - start)
        if self.total_changes > self.start_changes:
            self.record("changed_commits", 1)
        self.start_changes = self.total_changes
        self.savepoints.clear()


class Metrics:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.tests: dict[str, dict] = {}
        self.active: dict[str, Counter] | None = None
        self.lock = Lock()

    def pytest_runtest_logstart(self, nodeid):
        self.active = {"sqlite": Counter(), "file_sqlite": Counter()}
        self.tests[nodeid] = {"seconds": {}, "outcomes": {}, **self.active}

    def pytest_runtest_logreport(self, report):
        self.tests[report.nodeid]["seconds"][report.when] = report.duration
        self.tests[report.nodeid]["outcomes"][report.when] = report.outcome

    def pytest_runtest_logfinish(self):
        self.active = None

    def _count(self, key: str, amount: int = 1, *, group: str = "sqlite") -> None:
        # Some tests exercise concurrent writers on worker threads.
        counts = self.active
        if counts is not None:
            with self.lock:
                counts[group][key] += amount

    def on_connect(self, dialect, conn_rec, cargs, cparams):
        if dialect.dbapi is not sqlite3.dbapi2 or "factory" in cparams or not cargs:
            return
        path = str(cargs[0])
        if not path or path == ":memory:" or path.startswith("file::memory:") or "mode=memory" in path:
            return
        cparams["factory"] = partial(_FileConnection, record=partial(self._count, group="file_sqlite"))

    def on_sql(self, conn, cursor, statement, parameters, context, executemany):
        if conn.dialect.name != "sqlite" or self.active is None:
            return
        words = statement.lstrip()[:24].upper().split()
        if not words:
            return
        if words[0] in ("SELECT", "CREATE"):
            self._count(words[0].lower())
        elif words[0] in ("INSERT", "UPDATE", "DELETE", "REPLACE"):
            self._count("dml")
        elif words[:2] == ["BEGIN", "IMMEDIATE"]:
            self._count("begin_immediate")

    def on_commit(self, conn):
        if conn.dialect.name != "sqlite" or self.active is None or conn.closed or conn.invalidated:
            return
        driver = conn.connection.driver_connection
        with suppress(sqlite3.ProgrammingError):  # The driver may already be closed during a failure.
            if isinstance(driver, sqlite3.Connection) and driver.in_transaction:
                self._count("commit")

    def pytest_sessionfinish(self):
        self.totals: dict[str, Counter] = {"seconds": Counter(), "sqlite": Counter(), "file_sqlite": Counter()}
        for test in self.tests.values():
            for key, counts in self.totals.items():
                counts.update(test[key])
        data = json.dumps({"tests": self.tests, "totals": self.totals}, separators=(",", ":"))
        try:
            self.output.write_text(data + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"Could not write pytest metrics to {self.output}: {exc}", file=sys.stderr)

    def pytest_terminal_summary(self, terminalreporter):
        times = self.totals["seconds"]
        counts = self.totals["sqlite"]
        phases = " ".join(f"{phase}_s={times[phase]:.3f}" for phase in ("setup", "call", "teardown"))
        sql = " ".join(f"{key}={counts[key]}" for key in ("select", "dml", "create", "begin_immediate", "commit"))
        driver = self.totals["file_sqlite"]
        terminalreporter.write_line(
            f"ci-metrics tests={len(self.tests)} {phases} {sql} changed_commits={driver['changed_commits']} "
            f"execute_s={driver['execute_ns'] / 1e9:.3f} commit_s={driver['commit_ns'] / 1e9:.3f}"
        )
