# TASK-0026 · Isolate scientific inputs and retire obsolete readers

[简体中文](zh-CN.md) · [ADR-068](../../adr/0068-scientific-inputs.md) · [Handoff](handoff.md)

The maintainer reviewed the audit of a701147 and selected option B. This extends ADR-067 and supersedes requirements for historical readers and forwarders. Keep scientific definitions, units, selections, axes, masks, precision and weights. Discover six host families on first use and import independent calculators explicitly. Leave scientific domains unclassified.

Bin measurements consume read-only membership and geometry. Hosts own grouping, lazy reads, caches and registration. Numerical routines consume explicit values. Cross-family parameter conventions live under extensions/_shared. Each family owns its private helpers. Reading existing values and declaring plans should avoid activating unrelated calculations.

Retire the historical volume conversion, style and statistic aliases, dotted declarations, ambiguous short-name resolution, old object arrays and key tags, outdated table layouts and binary protocols. Keep valid user declarations, pinned observations, current scientific file formats, source-only fallbacks and both weighted quantile definitions. Fail explicitly. Never rewrite user data or import arbitrary names from a payload.

## Acceptance criteria

- [x] P0. Prevent partial registrations and dictionary key collisions.
- [x] P1. Isolate value readers, metadata, scenes and plans.
- [x] P2. Separate shared helpers and independent numerical routines.
- [x] P3. Unify read-only membership and geometry and reuse grouped moments.
- [x] P4. Consolidate host declarations and remove historical adapters.
- [x] P5. Verify scientific parity, generated files and the full suite.

## Outcome

The six host families discover new public files independently. The two calculator directories require explicit imports. Seven private helpers moved to their owning family. Shared numerical routines take arrays and measured values. Particle measurements borrow read-only geometry, membership and numeric columns. Bare arrays, saved visual values and scalar summaries no longer require the unrelated execution paths covered by the cold-process tests.

The Windows suite passed all 7,583 tests, including data, slow cases, SQLite and PostgreSQL. A further 270 tests passed against the unpacked wheel. Compared with a701147, all 164 bin declarations, 11 representative recipe identities and 177 numerical outputs matched. The latter included synthetic inputs and Gadget and AREPO samples. The current catalogue contains 30 post operations. See [ADR-068](../../adr/0068-scientific-inputs.md) for retired inputs and [the verification log](handoff.md) for test conditions. No archived user data was migrated.
