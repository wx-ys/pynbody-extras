# FEAT-0032 · Support optional SQLite WAL, checkpoints and online backups

[中文](zh-CN.md) · [Verification](handoff.md) · [User guide](../../database.md#local-sqlite-journals-checkpoints-and-backups) · [Prior measurements](../TASK-0010/en.md)

## Goal

The independent benchmark found that committing many small writes could be expensive on Windows. Let callers choose a journal for a local Database and measure the effect on complete application workloads.

## Acceptance

- [x] Preserve the file's journal by default. Accept explicit DELETE and WAL on writable opens, verify the effective mode and set FULL on every pooled connection.
- [x] Preserve namespace, read-only access and crash recovery. Exercise simultaneous first opens, reader snapshots and writer commits.
- [x] Inspect effective journal, synchronization, automatic checkpoint threshold and WAL file length. Expose passive, full, restart and truncate results. Long reads may delay progress.
- [x] Back up a live database, including committed WAL pages, to a new independently readable file. Keep the UUID and pinned receipts. Never replace existing files.
- [x] Compare identical full test inventories in fresh processes on each platform, reversing order for a second Windows pair. Keep ordinary compatibility jobs independent.

## Scope and measurement

Only the high-level Database configures its own engine. Standalone repositories, stores and caller-supplied engines retain their existing policies. A journal switch persists independently of schema setup. FULL is connection-local. The backup captures a SQLite snapshot at a transaction boundary. External input files and in-memory bindings remain external. The existing recovery protocol still applies if a snapshot catches an unfinished operation.

Enable `journal_compare` when [running CI manually](../TASK-0011/en.md). Each comparison job prepares the real data before timing and loads pandas for optional cases. A test-process plugin supplies the journal only to writable Database calls that omit it. Read-only calls, explicit journal tests, subprocesses and direct lower-level engines retain their own behavior. The plugin counts effective journal and synchronization settings at open. Comparisons reject skips, missing IDs or unexpected settings. Timings include all tests and have no performance threshold. The `journal-<runner>` artifacts contain JUnit, per-test driver timings, open counts and pair summaries. Distinguish JUnit suite time from total process time. Ordinary CI retains its non-data filter.

## Outcome

Database supports opt-in WAL, checkpoints and live backups. See the [journal comparisons](https://github.com/wx-ys/pynbody-extras/actions/runs/50077378988).

[PR #71](https://github.com/wx-ys/pynbody-extras/pull/71) merged on 2026-12-17 (`0f48836`). [Verification](handoff.md)
