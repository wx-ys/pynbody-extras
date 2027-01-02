# Established decisions

> **Historical register through ADR-030.** See the [design index](README.md) for later decisions, including [SQL backends](../adr/0032-flat-packages-and-sql-backends.md) and [current database requirements](../adr/0068-scientific-inputs.md).

These are reconciled records, not new approvals. ADR-001–005 were recorded in
the supplied V1 design, §21. Their identifiers are reserved; do not reuse them.

| ID | Constraint | Implementation at review |
|---|---|---|
| ADR-001 | ORM owns metadata/references; ResultStore owns payloads | FEAT-0003 implements the first association chain |
| ADR-002 | Adapt the existing Calculator DAG and EvalEngine | JobSpec uses the existing runner (ADR-017) |
| ADR-003 | Explicit project logical identity, separate locations | FEAT-0002, ADR-008 |
| ADR-004 | No default full content hashing | Revision optional; manual refresh, no fingerprint service |
| ADR-005 | Full default installation includes ORM; supported lightweight calculation path | ADR-019 introduced the split. [ADR-105](../adr/0105-single-distribution.md) retired it. |
| [ADR-006](../adr/0006-typed-simulation-store-identity.md) | Typed simulation keys; no legacy migration | BUG-0009 |
| [ADR-007](../adr/0007-immutable-result-versions.md) | Immutable saved versions and independent current cache | FEAT-0001 |
| [ADR-008](../adr/0008-configured-logical-snapshot-identity.md) | Optional revision and explicit loader identity / revision 可选、loader 语义由用户管理 | FEAT-0002 |
| [ADR-009](../adr/0009-orm-analysis-associations.md) | Separate commits, explicit recovery, no automatic GC | FEAT-0003 |
| [ADR-010](../adr/0010-explicit-snapshot-loading.md) | Explicit trusted loaders, local root snapshots | FEAT-0004 |

Python >=3.11 and pynbody >=2.8.0 are the current approved baseline. SQLite is
the verified relational backend; other dialects and platform combinations are
not certified by a Linux test run. No existing databases/caches require migration
in the current development scope. This does not imply that future released user
databases may be silently recreated.

For additions in the revised design, record a focused ADR **after human review**
and before architecture implementation. Review should explicitly approve the
public API, identity rules, serialization and failure behavior of that increment.
Do not infer approval for every future feature from permission to fix a bug.

## 2026-11-09 — newly accepted increments

User explicitly approved the complete contract review packet and packaging names/ownership in this chat.

- [ADR-011](../adr/0011-sample-cell-references.md): Pinned SampleTable cell references.
- [ADR-012](../adr/0012-run-execution-context.md): Invocation execution-context snapshots.
- [ADR-013](../adr/0013-local-external-file-references.md): Explicit local external-file result references.
- [ADR-014](../adr/0014-dag-value-postprocessors.md): Value-consuming postprocessors on the existing DAG.
- [ADR-015](../adr/0015-catalogue-object-metadata.md): Catalogue-scoped object metadata.
- [ADR-016](../adr/0016-replayable-particle-selections.md): Root-relative replayable particle selections.
- [ADR-017](../adr/0017-root-input-job-manifests.md): Versioned root-input job manifests.
- [ADR-018](../adr/0018-serial-recorded-studies.md): Serial studies through recorded runs.
- [ADR-019](../adr/0019-full-core-distribution-ownership.md): approved full/core names and exclusive file ownership.


## Database and calculator follow-ups

Status and scope live in the linked records. Review items do not imply approval for future changes.

| Decision | Record |
| --- | --- |
| Database interface and studies | [ADR-020](../adr/0020-database-user-interface.md), [ADR-021](../adr/0021-database-studies-and-detached-tables.md) |
| Pipeline scopes, selections and discovery | [ADR-022](../adr/0022-pipeline-transform-scopes.md), [ADR-023](../adr/0023-selection-observations.md), [ADR-024](../adr/0024-saved-members-and-output-discovery.md) |
| Replay, measurements and trees | [ADR-025](../adr/0025-readable-keys-and-bin-values.md), [ADR-026](../adr/0026-particle-overlap-and-sublink.md) |
| Timelines, batches and particle reuse | [ADR-027](../adr/0027-study-timeline-and-batches.md), [ADR-028](../adr/0028-particle-cache.md) |
| Implementation ownership and checks | [ADR-029](../adr/0029-implementation-ownership.md) |
| Native family fields and signature version | [ADR-030](../adr/0030-filter-family-views.md) |
