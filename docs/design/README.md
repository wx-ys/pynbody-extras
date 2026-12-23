# Design and implementation records

[中文](README.zh-CN.md) · [Architecture and ownership](architecture.md) · [Open work](../work/INDEX.md) · [History](../history/README.md)

Start with [CONTEXT.md](../../CONTEXT.md) for current contracts and the
[package map](../../pynbodyext/README.md) for working examples. The design
reviews below explain how those contracts evolved. Check the status of each
[architecture decision](../adr/) before applying a proposal. Work item status
comes from `docs/work/<ID>/meta.json`.

[Progressive disclosure proposal](../adr/0059-progressive-disclosure.md) · [API evidence](../agent/audit.md)

## Find the owner of a change

| Area | Implementation and tests | Decisions and evidence |
| --- | --- | --- |
| Imports, ownership and deferred cycles | [Package rules](../../pynbodyext/AGENTS.md), [layer tests](../../tests/test_package_layers_contract.py) | [ADR-029](../adr/0029-implementation-ownership.md), [TASK-0004](../work/TASK-0004/en.md), [SPIKE-0004](../work/SPIKE-0004/en.md) and the subsequent [package split](../adr/0032-flat-packages-and-sql-backends.md) |
| Calculation, replay and result discovery | [Calculator](../../pynbodyext/calculate/AGENTS.md), [identity tests](../../tests/test_logical_snapshot_identity.py) | [Data flow review](calculator-data-2026-12-12.md), [identity decoding proposal](../work/SPIKE-0005/en.md) |
| Typed bin measurements and postprocessing | [Bin extensions](../../pynbodyext/calculate/bins/AGENTS.md), [migration tests](../../tests/test_bin_property_migration.py) | [ADR-033](../adr/0033-bin-measurements-and-posts.md), [FEAT-0044](../work/FEAT-0044/en.md) |
| Stored results, metadata and SQL engines | [Database](../../pynbodyext/database/AGENTS.md), [ORM](../../pynbodyext/orm/AGENTS.md), [SQL](../../pynbodyext/sql/AGENTS.md), [backend tests](../../tests/test_sql_workflows.py) | [FEAT-0033](../work/FEAT-0033/en.md), [SQLite journal options](../work/FEAT-0032/en.md) |
| Replay, notebook cards and images | [Display tests](../../tests/test_display_styles.py), [image tests](../../tests/test_plot_image_bins.py) | [ADR-031](../adr/0031-replay-and-display-boundaries.md), [TASK-0007](../work/TASK-0007/en.md), [HTML dispatch review](../work/TASK-0005/en.md) |
| Simulation imaging and figure layout | [Scenes](../../pynbodyext/viz/README.md), [panels](../observation_panels.md) | [ADR-056](../adr/0056-simulation-imaging-and-figures.md), [three-method comparison](../work/SPIKE-0007/en.md) |
| SPH projection scheduling, smoothing lengths and zooms | [Bins](../../pynbodyext/calculate/bins/README.md), [benchmarks](../../benchmarks/README.md) | [ADR-057](../adr/0057-compatible-sph-execution.md) |
| Native kernels and array ownership | [C++ guide](../../cpp/README.md), [array tests](../../tests/test_gravity_views.py) | [Particle measurements](../adr/0034-particle-measurement-kernels.md), [projections](../adr/0035-projection-kernels.md), [deposition](../adr/0036-deposition-and-catalogue-reductions.md), [binning and gravity](../adr/0037-bin-assignment-and-direct-gravity.md), [buffer ownership](../adr/0038-native-array-ownership.md) |
| Centre-sampled SPH | [Pair builder](../../cpp/image/scatter.cpp), [shared slabs](../../tests/test_sph_multifield.py) | [ADR-058](../adr/0058-centre-sampled-sph.md), [SPIKE-0008](../work/SPIKE-0008/en.md) |

## Reproduce a scientific result

- Before interpreting a new TNG50 timeline, compare the main branch, missing points and pinned versions with an independently checked cutout. [TASK-0006](../work/TASK-0006/en.md) tracks this validation. See [SubLink and overlap](../adr/0026-particle-overlap-and-sublink.md) and [timelines and batches](../adr/0027-study-timeline-and-batches.md).
- Before reusing older results, check [gas fields in family views](../work/BUG-0019/en.md) and [nondefault gravity settings](../work/BUG-0018/en.md). [PR #63](https://github.com/wx-ys/pynbody-extras/pull/63) also covered [linear color limits](../work/BUG-0020/en.md) and [catalogue retries](../work/SPIKE-0003/en.md). Its Windows, Ubuntu and macOS results apply to that revision.

## Database design history

| Review | Decisions and implementation |
| --- | --- |
| [Particle membership and output queries](database-member-queries-2026-11-19.md) | [Six acceptance stages in Chinese](2026-11-19-pipeline-membership-and-result-queries-plan.zh-CN.md), [ADR-024](../adr/0024-saved-members-and-output-discovery.md) |
| [Studies and detached tables](database-study-2026-11-16.md) | [ADR-021](../adr/0021-database-studies-and-detached-tables.md), [SPIKE-0002](../work/SPIKE-0002/en.md) and [FEAT-0018](../work/FEAT-0018/en.md) cover reuse, failed cells and reopening |
| [Database user interface](database-ux-2026-11-14.md) | [ADR-020](../adr/0020-database-user-interface.md), [PR #55](https://github.com/wx-ys/pynbody-extras/pull/55) for FEAT-0013–0017 and the [user guide](../database.md) |

## V1 records from 2026-11-09

The [V1 design](v1-2026-11-09.md) and [implementation review](review-2026-11-09.md)
used `5df15dd` as their baseline. They drew on the original design, sections 21–22.7,
project requirements, prior decisions, source and tests. The October 22
Workspace/Artifact rebuild remains a historical alternative.

- Follow the [roadmap](implementation-roadmap.md), [decision register](decisions.md) and [contract review](implementation-approval.md) for the origins of ADR-011–019. FEAT-0010 records the particle family ordering restriction.
- The [local delivery review](local-delivery-review-2026-11-09.md) preceded the [integration record](integration-2026-11-09.md). The latter lists the merges and verification for BUG-0010–0012, FEAT-0005–0012 and TASK-0002.
- Compare the [packaging proposal](packaging-decision.md), [distribution ownership](../adr/0019-full-core-distribution-ownership.md) and [installation matrix](installation-matrix.md). The [November ledger](../history/2026-11.md) links to the archived work items and handoffs.
