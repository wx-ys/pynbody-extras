# BUG-0033 · Keep graph execution, recipe replay and result publication consistent

[简体中文](zh-CN.md) · [Handoff](handoff.md) · [ADR-097](../../adr/0097-execution-and-replay.md)

## Scope

Stage 3 of the architecture review. Compare each graph to isolated evaluations on the same ordered particles. A hit is valid only if the requested work and its evidence are interchangeable. Keep the existing Calculator, Pipeline, pynbody and optional store boundaries.

## Review controls

Serialize concurrent access by adapters sharing a SQLite StaticPool. Roll back class shortcuts if provider publication fails. Check typed constants across a round trip, full run-level recording and Study planning, preflight and execution against a previously saved total. Ordinary reads must keep reusing available data.

## Acceptance

- [x] Execution. Reject declared cycles and accept shared subgraphs. Preserve retained intermediates and distinct recording requests. Isolate temporary views and reusable mask buffers. Invalidate reads after writes, even with explicit caching. Do not reuse partially successful branches or publish a changed recipe.
- [x] Identity. Keep arithmetic operand types and ordered comparisons, extended precision and concrete implementations distinct. Check direct and nested measurements, both cache orders, historical versions and fresh-process reconstruction. Report unavailable method versions before replay.
- [x] Discovery. An interrupted or failed family cannot expose partial registrations or report success on retry. Unrelated families remain available.
- [x] Publication. Test interrupted in-memory and SQLite writes, including autocommit and reentrant access. Check history, pointers and pinned reads after failure and after a successful retry.
- [x] Replay integrity. Reject duplicate JSON keys, duplicate output bindings, conflicting catalogue labels and inconsistent relational identity columns. Preserve existing scientific fixture digests for equivalent keyword calls.

Test a saved total followed by a request for an intermediate value through both a standalone store and database auto mode. Preserve the first pin and the ordinary cache hit.

Retain the existing acceptance controls for confirmed database receipts, historical pins and input calibration. No new scientific formula, remapping of old values or general database migration.
