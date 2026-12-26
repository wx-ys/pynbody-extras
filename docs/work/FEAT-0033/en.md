# FEAT-0033: Separate package responsibilities and support SQL backend plugins

[中文](zh-CN.md) · [Verification](handoff.md)

## Scope

Give contributors a short route from a public API to its implementation and tests.
Separate SQL backend policy from scientific calculation, persistence coordination and object mapping.

## Acceptance criteria

- [x] The package map links to local guides and test instructions. Keep shared vocabulary and invariants accessible.
- [x] Check the dependency graph, startup imports and optional dependencies. Reduce deferred cycles without adding exceptions.
- [x] Move dialect and connection policy behind a tested extension point. Preserve SQLite paths, read-only opening, transaction ownership, receipts, WAL and backup.
- [x] Verify supported backends, document their limitations and record the architecture decision for review.

## Decision and use

[ADR-032](../../adr/0032-flat-packages-and-sql-backends.md) records the requested breaking change.
Use `pynbodyext.calculate`, `pynbodyext.sublink` and `pynbodyext.sql` directly.
Keep the distribution names and explicit recipe identifiers. Choose a SQLite
path or PostgreSQL URL, or inject a backend on this engine only. See the
[package map](../../../pynbodyext/README.md) and [connection guide](../../database.md#choose-a-backend).

Both engines support versioned results, input and member registration, recovery,
catalogues and Study. SQLite file maintenance remains SQLite-specific.
Switching the URL does not migrate a database.

## Outcome

The flat package layout and per-engine SQL backends preserve stored recipe identities. See [ADR-032](../../adr/0032-flat-packages-and-sql-backends.md).

[PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) merged on 2026-12-20 (`05ee218`). [Verification](handoff.md)
