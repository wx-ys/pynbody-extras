"""Opt-in pytest timings and SQLite operation counts for the current process.

Use `python -m pytest -p scripts.ci_metrics --ci-metrics=metrics.json`.
Count successful SQLAlchemy cursor executions, including one per executemany,
and commit events with a live SQLite transaction. A commit event precedes the
driver call and does not imply a disk write.
"""

import json
import sqlite3
import sys
from collections import Counter
from contextlib import suppress
from functools import partial
from pathlib import Path
from threading import Lock


def pytest_addoption(parser):
    parser.addoption("--ci-metrics", type=Path, metavar="PATH", help="Write test timings and SQLite counts as JSON")


def pytest_configure(config):
    output = config.getoption("ci_metrics")
    if output is None:
        return

    from sqlalchemy import Engine, event

    observer = Metrics(output)
    config.pluginmanager.register(observer)
    for name, callback in (("after_cursor_execute", observer.on_sql), ("commit", observer.on_commit)):
        event.listen(Engine, name, callback)
        config.add_cleanup(partial(event.remove, Engine, name, callback))


class Metrics:
    def __init__(self, output: Path) -> None:
        self.output = output
        self.tests: dict[str, dict] = {}
        self.active: Counter[str] | None = None
        self.lock = Lock()

    def pytest_runtest_logstart(self, nodeid):
        self.active = Counter()
        self.tests[nodeid] = {"seconds": {}, "sqlite": self.active}

    def pytest_runtest_logreport(self, report):
        self.tests[report.nodeid]["seconds"][report.when] = report.duration

    def pytest_runtest_logfinish(self):
        self.active = None

    def _count(self, key: str) -> None:
        # Some tests exercise concurrent writers on worker threads.
        counts = self.active
        if counts is not None:
            with self.lock:
                counts[key] += 1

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
        self.totals: dict[str, Counter] = {"seconds": Counter(), "sqlite": Counter()}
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
        terminalreporter.write_line(f"ci-metrics tests={len(self.tests)} {phases} {sql}")
