"""Compare transaction sizes on fresh SQLite files and in memory using only the standard library."""

import argparse
import json
import platform
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

ROWS = [(i, "v" * 120) for i in range(120)]
TRANSACTIONS = (120, 12, 1)
REPETITIONS = 5
JOURNALS = {"file": "delete", "memory": "memory", "wal": "wal"}


def _configure_file(db: sqlite3.Connection, journal: str) -> None:
    pragma = {"delete": "PRAGMA journal_mode=DELETE", "wal": "PRAGMA journal_mode=WAL"}[journal]
    if db.execute(pragma).fetchone()[0] != journal:
        raise RuntimeError(f"SQLite cannot enable {journal} on the benchmark filesystem")
    db.execute("PRAGMA synchronous=FULL")
    if journal == "wal":
        db.execute("PRAGMA wal_autocheckpoint=0")


def _sample(target: Path | str, transactions: int, journal: str = "delete") -> tuple[float, dict]:
    batch_size = len(ROWS) // transactions
    batches = [ROWS[i : i + batch_size] for i in range(0, len(ROWS), batch_size)]
    with closing(sqlite3.connect(target)) as db:
        if journal != "memory":
            _configure_file(db, journal)
        settings = {
            "journal_mode": db.execute("PRAGMA journal_mode").fetchone()[0],
            "synchronous": db.execute("PRAGMA synchronous").fetchone()[0],
        }
        db.execute("CREATE TABLE entries (id INTEGER PRIMARY KEY, data TEXT)")
        if journal == "wal":
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()  # Exclude the schema.

        # Time only the inserts and their transactions. Keep the same 120 execute calls in every case.
        start = perf_counter_ns()
        for batch in batches:
            with db:
                for row in batch:
                    db.execute("INSERT INTO entries VALUES (?, ?)", row)
        elapsed_ms = (perf_counter_ns() - start) / 1_000_000
        if journal == "wal":
            start = perf_counter_ns()
            busy, written, copied = db.execute("PRAGMA wal_checkpoint(FULL)").fetchone()
            settings["checkpoint_ms"] = (perf_counter_ns() - start) / 1_000_000
            if busy or copied != written or written <= 0:
                raise RuntimeError("SQLite benchmark did not checkpoint every WAL frame")

        if db.in_transaction or db.execute("SELECT id, data FROM entries ORDER BY id").fetchall() != ROWS:
            raise RuntimeError("SQLite benchmark failed to commit the expected rows")
        return elapsed_ms, settings


def _measure(mode: str, directory: Path) -> dict:
    samples: dict[int, list[float]] = {n: [] for n in TRANSACTIONS}
    checkpoints: dict[int, list[float]] = {n: [] for n in TRANSACTIONS}
    for iteration in range(REPETITIONS + 1):
        order = TRANSACTIONS if iteration % 2 == 0 else reversed(TRANSACTIONS)
        for n in order:
            target = ":memory:" if mode == "memory" else directory / f"{mode}-{iteration}-{n}.sqlite"
            elapsed_ms, settings = _sample(target, n, JOURNALS[mode])
            if iteration:  # The first round warms up every transaction size.
                samples[n].append(elapsed_ms)
                if mode == "wal":
                    checkpoints[n].append(settings.pop("checkpoint_ms"))
    medians = {n: median(values) for n, values in samples.items()}
    print(
        f"sqlite-benchmark mode={mode} journal_mode={settings['journal_mode']} synchronous={settings['synchronous']} "
        + " ".join(f"tx{n}_ms={value:.3f}" for n, value in medians.items())
    )
    result = {**settings, "samples_ms": samples, "median_ms": medians}
    if mode == "wal":
        costs = {n: median(values) for n, values in checkpoints.items()}
        result.update(checkpoint_samples_ms=checkpoints, checkpoint_median_ms=costs)
        print("sqlite-wal-checkpoint " + " ".join(f"tx{n}_ms={value:.3f}" for n, value in costs.items()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Write raw timings and medians to this JSON file")
    args = parser.parse_args()
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "rows": len(ROWS),
    }
    print("sqlite-benchmark " + " ".join(f"{k}={v}" for k, v in info.items()))
    with TemporaryDirectory(prefix="sqlite-benchmark-") as tmp:
        modes = {mode: _measure(mode, Path(tmp)) for mode in JOURNALS}
    args.output.write_text(json.dumps({**info, "modes": modes}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
