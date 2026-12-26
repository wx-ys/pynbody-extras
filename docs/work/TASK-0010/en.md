# TASK-0010 · Batch SQLite writes and compare revisions on one Windows runner

[中文](zh-CN.md) · [Verification](handoff.md) · [Registration and timing](../TASK-0009/en.md)

## Motivation

On [main after #69](https://github.com/wx-ys/pynbody-extras/actions/runs/50062758859), Windows took 359.09 seconds in pytest. In a separate SQLite benchmark 120 file transactions took 3,474 ms on that machine. A reservation or active commit can finish without modifying any rows. Measure successful file commits with row changes and compare the same tests within one Windows job.

## Acceptance

- [x] Register the catalogue, adapter and ordered inventory in one transaction. Keep a rejected row out of the accepted prefix and allow a retry. Bind an explicit subhalo and its exact Selection atomically.
- [x] Register missing selected Study recipes when the first cell starts. Create a Run only for a cell actually attempted. Keep planning, collection, manual mode and failed preflight free of registration writes.
- [x] Persist a cache hit's pinned receipt with its running row. Publish the Run link, summary and observed selections together. Keep loading, execution and independent payload storage outside that transaction.
- [x] Observe file-backed driver statement time, commit time and successful commits with row changes. Test rollback, savepoints and failed commits. Preserve prior operation counts and JUnit output.
- [x] Compare DELETE and WAL at FULL synchronization. Report WAL checkpoint costs separately. Verify committed and uncommitted data after a process exits. Isolate pure validation cases in memory while keeping file-backed integration coverage.
- [x] Run the two revisions on one Windows runner with a common observer. Also retain all three ordinary CI jobs.

## Transaction boundaries

The catalogue adapter captures membership before reserving a writer. The repository loads existing keys once and inserts missing keys in pages of 500 within the same transaction. On a row constraint failure the page savepoint rolls back. Replaying that page with per-row savepoints preserves the previously accepted prefix, including when a trigger fails after inserting. A subhalo binding failure rolls back the new object and Selection together.

Study preflight collects missing recipes only for selected columns. The first attempted Run rechecks them under the writer reservation. The current cell still checks its own recipe. Unattempted cells have no Run. The first commit finishes before particle IO. A fresh save still records intent and an exact receipt separately before the store commits the payload. Final metadata publication shares the Run completion transaction. A publication failure leaves the Run running and the payload recoverable by its exact receipt. A cache hit already has a pinned version and can record its receipt with the Run. The production schema and SQLite synchronization and journal policies are unchanged.

## CI protocol

In [manual CI](../TASK-0011/en.md), set `sqlite_baseline` to a commit or branch to enable the Windows comparison. The job separately checks out the baseline and the selected workflow revision. It checks that the Python version file and lock file match and installs each workspace with frozen dependencies. It runs the standard non-data suite in base then head order. It repeats eight database modules in head then base order. Each run uses the same candidate observer in a fresh process. The `windows-sqlite-comparison` artifact includes four raw reports and a summary. Paired totals use all baseline node IDs including optional skips. A missing baseline case fails the comparison. Process time includes collection and any new cases. Timing has no pass threshold.

The three standard jobs keep `pytest-<runner>` artifacts. The `file_sqlite` fields in `ci-metrics.json` track SQLAlchemy's standard file-backed sqlite3 driver in the pytest process. The cursor timer includes execute and executemany, excluding result fetching. Commit time includes active commit attempts. A successful commit counts once when the connection's row-change counter increased after accounting for rolled-back work. DDL alone, memory databases, custom connection factories, raw SQL commits and subprocesses are outside this count. Thread timings can overlap. These metrics do not count physical flushes.

The independent benchmark uses fresh databases and the same 120 inserts per sample. It disables automatic WAL checkpoints only in this benchmark and times an explicit FULL checkpoint after each WAL sample. Both disk modes retain FULL synchronization. Five measured rounds follow a warmup. Compare the same job type across revisions. Runner variation remains possible even within a single job.

## Outcome

Batched writes passed the [platform checks and paired Windows run](https://github.com/wx-ys/pynbody-extras/actions/runs/50068081915).

[PR #70](https://github.com/wx-ys/pynbody-extras/pull/70) merged on 2026-12-17 (`2fe6d59`). [Verification](handoff.md)
