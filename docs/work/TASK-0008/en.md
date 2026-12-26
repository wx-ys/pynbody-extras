# TASK-0008 · Reduce SQLite setup costs and measure cross-platform CI time

[中文](zh-CN.md) · [Verification](handoff.md) · [Transaction boundaries](../SPIKE-0004/en.md)

## Context

The [PR #67 run](https://github.com/wx-ys/pynbody-extras/actions/runs/49836298094) spent 998.28 seconds in pytest on Windows. Ubuntu took 122.90 seconds and macOS took 182.43 seconds. Each job passed 2,437 tests. Three intervals dominated by Database, ORM and Study tests accounted for about 86% of the Windows versus Ubuntu difference. The driver issued 51 CREATE statements outside an explicit transaction for each new Database in the local trace.

## Acceptance

- [x] Initialize the default SQLite schema and first Database UUID atomically. On failure keep pre-existing tables and allow a retry. Concurrent first opens must agree on one UUID.
- [x] Avoid a writer lock and redundant namespace insert when reopening a complete database. Preserve read-only and create-disabled paths, custom prefixes, translated schemas and caller-controlled transaction policies.
- [x] Reuse only empty ORM and store schemas across fixture invocations. Each test must own its writable files. Keep file-backed initialization, recovery and reopen coverage.
- [x] Reduce repeated setup writes while retaining all nine origins in the bind-limit case.
- [x] Keep the three operating systems and existing test selection. Publish the slowest timings and a separate JUnit XML artifact per job. Compare the PR with PR #67 and the resulting push with the [prior main run](https://github.com/wx-ys/pynbody-extras/actions/runs/49840498016).

## Decision

The SQLAlchemy adapter already owns optional relational storage. Its private table initializer accepts a caller-owned connection. Under the default SQLite driver the adapter checks for missing tables, obtains a write reservation with `BEGIN IMMEDIATE` only if needed, then lets SQLAlchemy check again under the lock. This closes the first-open race. Drivers with a transaction already in progress or explicit autocommit retain their policies. Other dialects retain SQLAlchemy's normal DDL handling.

Database creates the repository and tracked store with initialization disabled, then creates all three sets of tables and the first namespace on its own connection. Existing databases keep their UUID. Receipt writes, payload commits and confirmation remain separate so recovery can identify a durable payload after a failure. Particle operations stay outside the write transaction. The schema, dependency graph and durability settings remain unchanged.

## Measurement

Use elapsed seconds from the pytest summary and the first and last logged timestamps for job time. Queue time is excluded. Compare the same event types separately and record changes in test counts. Treat hosted runner times as observations with machine-to-machine variation.

## Outcome

SQLite setup costs and platform timings are recorded in the PR and the [compatibility run](https://github.com/wx-ys/pynbody-extras/actions/runs/49850401519).

[PR #68](https://github.com/wx-ys/pynbody-extras/pull/68) merged on 2026-12-17 (`1d6d179`). [Verification](handoff.md)
