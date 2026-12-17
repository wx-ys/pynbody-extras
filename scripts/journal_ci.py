"""Run both journal modes on the same checkout and runner, with full pytest coverage."""

import argparse
import json
import sqlite3
import subprocess
import sys
from collections import Counter
from functools import wraps
from pathlib import Path
from threading import Lock
from time import perf_counter
from xml.etree.ElementTree import parse

from scripts.compare_sqlite_ci import paired_totals


def pytest_addoption(parser):
    parser.addoption("--database-journal", choices=("delete", "wal"))
    parser.addoption("--journal-report", type=Path)


def pytest_configure(config):
    """Change only ordinary writable Database opens in this test process."""
    mode = config.getoption("database_journal")
    if mode is None:
        return

    from pynbodyext import Database

    counts = Counter()
    lock = Lock()
    original = Database.__init__

    @wraps(original)
    def measured(db, path, **kwargs):
        if kwargs.get("read_only") or "journal_mode" in kwargs:
            return original(db, path, **kwargs)
        original(db, path, journal_mode=mode, **kwargs)
        with lock:
            counts[f"{db.journal_mode}/{db.synchronous}"] += 1

    def finish():
        Database.__init__ = original
        config.getoption("journal_report").write_text(json.dumps(counts), encoding="utf-8")

    config.add_cleanup(finish)
    Database.__init__ = measured


def compare(delete: dict, wal: dict) -> dict:
    """Reject mismatched test inventories and missing or incorrect journal observations."""
    if delete["tests"].keys() != wal["tests"].keys():
        raise ValueError("the two suites must contain identical cases")
    old, new = paired_totals(delete["tests"], wal["tests"])
    for name, trial, row in (("delete", delete, old), ("wal", wal, new)):
        opens = trial["modes"].get(f"{name}/FULL", 0)
        if not opens or len(trial["modes"]) != 1:
            raise ValueError(f"unexpected journal observations for {name}: {trial['modes']}")
        row.update(opens=opens, process_s=trial["process_s"], pytest_s=trial["pytest_s"])
    return {"delete": old, "wal": new}


def measure(mode: str, output: Path) -> dict:
    metrics = output / f"{mode}.json"
    xml = output / f"{mode}.xml"
    report = output / f"{mode}-opens.json"
    args = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "--tb=short",
        "-p",
        "scripts.ci_metrics",
        f"--ci-metrics={metrics}",
        "-p",
        "scripts.journal_ci",
        f"--database-journal={mode}",
        f"--journal-report={report}",
        f"--junitxml={xml}",
    ]
    print(f"Running full suite with {mode}/FULL", flush=True)
    start = perf_counter()
    subprocess.run(args, check=True)
    elapsed = perf_counter() - start
    suite = parse(xml).getroot().find("testsuite")
    if suite is None or int(suite.attrib["skipped"]):
        raise ValueError(f"{mode} requires a complete suite without skips")
    tests = json.loads(metrics.read_text(encoding="utf-8"))["tests"]
    if len(tests) != int(suite.attrib["tests"]):
        raise ValueError(f"incomplete metrics for {mode}")
    return {
        "tests": tests,
        "modes": json.loads(report.read_text(encoding="utf-8")),
        "process_s": elapsed,
        "pytest_s": float(suite.attrib["time"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reverse-repeat", action="store_true")
    args = parser.parse_args()
    orders = [("delete", "wal")]
    if args.reverse_repeat:
        orders.append(("wal", "delete"))
    print(f"Python {sys.version} SQLite {sqlite3.sqlite_version}", flush=True)
    for order in orders:
        directory = args.output / "-".join(order)
        directory.mkdir(exist_ok=True, parents=True)
        runs = {mode: measure(mode, directory) for mode in order}
        result = compare(**runs)
        print("journal-compare", directory.name, json.dumps(result), flush=True)
        (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
