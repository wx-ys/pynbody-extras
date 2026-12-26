# TASK-0009 · Streamline SQLite registration and measure CI workloads

[中文](zh-CN.md) · [Verification](handoff.md) · [Schema initialization](../TASK-0008/en.md)

## Context

The [previous main run](https://github.com/wx-ys/pynbody-extras/actions/runs/49850401519) passed 2,448 tests per platform. Pytest took 263.20 seconds on Windows, 85.78 on Ubuntu and 149.38 on macOS. The 30 slowest Windows cases together took 52.23 seconds. Repeated registration affected many other cases as well.

## Acceptance

- [x] Recheck an existing SQLite input or recipe with one read in the repository, even while a second connection has reserved the writer. Validate identity, hierarchy, URI and recipe contents. Recheck misses under the write lock.
- [x] In Database, validate replay facts and exact selections on a consistent read. Write missing metadata atomically. Retain staged member promotion, receipt validation and recovery. Avoid loading unrelated locations during confirmation.
- [x] Reuse only immutable setup inputs. Isolate writable files, arrays, Study definitions and database UUIDs. Scan the checked-out package once per import mode while scanning generated sources independently.
- [x] Preserve the three CI platforms, selection and JUnit XML. Record setup, call and teardown durations together with per-test SQLite operation counts. Measure standalone file and memory databases after pytest on each runner.

## Registration and recovery

The repository owns key lookup and the locked recheck. Database closes its read snapshot before requesting a writer. A first registration now writes the root, location, description and optional exact view together. A failed description cannot leave an orphan location. Completion validates the hierarchy through the replay description in the operation's read snapshot. No read or write transaction spans particle loading or execution. Save intent, exact receipt, payload and confirmation retain their separate durability boundaries. No schema, journal or synchronization settings change.

## Reproduction

```sh
uv run --no-sync python -m pytest -m "not data" -q -rs -p scripts.ci_metrics --ci-metrics=ci-metrics.json --durations=30 --durations-min=0.2 --junitxml=pytest-results.xml
uv run --no-sync python -I -S scripts/benchmark_sqlite.py --output sqlite-benchmark.json
```

Each `pytest-<runner>` artifact contains these three files. The opt-in observer counts successful SQLAlchemy cursor executions by leading keyword in the pytest process. It counts each executemany once. A commit event counts an active SQLite transaction, including transactions without row changes. It cannot measure physical flushes, direct sqlite3 execution or child processes. Only timings and counts are collected alongside test identifiers.

The standalone benchmark uses the standard library with the driver's defaults. It inserts the same 120 rows in 120, 12 or one transaction, using a fresh database for each sample. It excludes creation and verification from timing, reverses the order between rounds, and reports five samples and their median after one warmup. The JSON includes Python and SQLite versions, journal and synchronization modes. Compare PR to [PR #68](https://github.com/wx-ys/pynbody-extras/actions/runs/49848778215) and push to push. Report pytest separately from the full job including the benchmark. Timings are diagnostic and vary across hosted runners.

## Outcome

Registration changes passed the [three-platform checks](https://github.com/wx-ys/pynbody-extras/actions/runs/50061227180).

[PR #69](https://github.com/wx-ys/pynbody-extras/pull/69) merged on 2026-12-17 (`178c369`). [Verification](handoff.md)
