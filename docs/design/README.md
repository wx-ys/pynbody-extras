# Design and implementation records

[Architecture and ownership](architecture.md) · [Open work](../work/INDEX.md) · [History](../history/README.md)

Pick an owner in the [package map](../../pynbodyext/AGENTS.md), then [locate](../agent/locate.md)
the declaration, callers and tests. Usage belongs in topical guides. Local references and tests
define current behavior. ADRs preserve rationale, assumptions and scope. Later decisions take
precedence. Dated proposals describe earlier choices. Use the work index for progress and the
ID in history to recover an earlier checkout.

## Find the owner of a change

| Area | Implementation and tests | Decisions and evidence |
| --- | --- | --- |
| Installation and upgrades | [Root project](../../pyproject.toml), [artifact checks](../../scripts/check_installation_artifacts.py) | [ADR-105](../adr/0105-single-distribution.md) |
| Snapshot readers and derived arrays | [Data layer](../../pynbodyext/snapshots/AGENTS.md) · [Native reads](../../tests/test_arepo_snapshot.py) | [ADR-080 and reuse audit](../adr/0080-snapshot-boundary.md) |
| Measurement frames | [Transforms](../../pynbodyext/transforms/README.md), [exit tests](../../tests/test_transform_exit_safety.py) | [ADR-093](../adr/0093-measurement-frames.md) |
| Local changes and shared contracts | [Validation and change scope](locality.md) | [ADR-079](../adr/0079-local-contracts.md) |
| Imports, ownership and deferred cycles | [Package rules](../../pynbodyext/AGENTS.md), [layer tests](../../tests/test_package_layers_contract.py) | [Module ownership](../adr/0029-implementation-ownership.md), [framework boundaries](../adr/0067-framework-boundaries.md) |
| Installed tool catalogue | [Reader](../agent/disclosure.md), [API audit](../agent/audit.md), [catalogue tests](../../tests/test_flat_discovery.py) | [ADR-069](../adr/0069-flat-disclosure.md) defines the flat map returned by `disclose()` |
| Filaments and transport | [Guide](../filaments.md), [numerical controls](../../tests/test_filament_numerics.py) and [section tests](../../tests/test_filament_measurements.py) | [ADR-077](../adr/0077-filaments.md) separates geometry, density ridges and component persistence |
| Scientific providers and independent calculators | [Authoring](../../pynbodyext/extensions/README.md), [host tests](../../tests/test_host_lifecycle.py) | [Explicit imports](../adr/0066-explicit-calculators.md), [input and registration rules](../adr/0068-scientific-inputs.md) |
| Calculation, replay and result discovery | [Calculator](../../pynbodyext/calculate/AGENTS.md), [identity tests](../../tests/test_logical_snapshot_identity.py) | [Input identity](../adr/0062-scientific-consistency.md), [lookups](../adr/0063-scientific-lookups.md), [recipe snapshots](../adr/0064-recipe-snapshots.md) |
| Typed bin measurements and postprocessing | [Bin extensions](../../pynbodyext/calculate/bins/AGENTS.md), [migration tests](../../tests/test_bin_property_migration.py) | [Measurement types](../adr/0033-bin-measurements-and-posts.md), [weighted queries](../adr/0054-weighted-query-contract.md) |
| Halo boundaries | [Profile and particle measurements](../splashback.md), [orbit controls](../../tests/test_splashback_orbits.py) | [ADR-076](../adr/0076-halo-boundaries.md) |
| Actions and stellar transport | [Canonical coordinates](../actions.md), [migration budgets](../migration.md), [replay](../../tests/test_action_workflow.py) | [ADR-090](../adr/0090-actions-and-migration.md) |
| Projected structure | [Models and measurements](../photometric_decomposition.md), [replay](../../tests/test_photometry_workflow.py) | [ADR-084](../adr/0084-photometric-decomposition.md), [ADR-091](../adr/0091-photometric-calibration.md) |
| Orbit superposition | [Frames and assumptions](../schwarzschild.md), [analytic controls](../../tests/test_schwarzschild_science.py) | [ADR-085](../adr/0085-orbit-superposition.md) |
| Stellar membership and identity | [Methods and budgets](../stellar_decomposition.md), [workflow](../../tests/test_stellar_workflow.py) | [ADR-082](../adr/0082-stellar-decomposition.md) |
| Stellar component maps | [Projection and phase planes](../stellar_maps.md), [tests](../../tests/test_stellar_maps.py) | [ADR-083](../adr/0083-stellar-maps.md) |
| Tensor virial analysis | [Observers and control volumes](../tensor_virial.md), [analytic controls](../../tests/test_tensor_virial.py) | [ADR-092](../adr/0092-tensor-virial.md) |
| Stored results, metadata and SQL engines | [Database](../../pynbodyext/database/AGENTS.md), [ORM](../../pynbodyext/orm/AGENTS.md), [SQL](../../pynbodyext/sql/AGENTS.md), [backend tests](../../tests/test_sql_workflows.py) | [SQL backends](../adr/0032-flat-packages-and-sql-backends.md), [SQLite journal options](../database.md#local-sqlite-journals-checkpoints-and-backups) |
| Replay, notebook cards and images | [Display tests](../../tests/test_display_styles.py), [image tests](../../tests/test_plot_image_bins.py) | [ADR-031](../adr/0031-replay-and-display-boundaries.md) |
| Simulation imaging and figure layout | [Scenes](../../pynbodyext/viz/README.md), [panels](../observation_panels.md) | [Interactive observations](../adr/0055-interactive-observations.md), [numerical imaging and drawing](../adr/0056-simulation-imaging-and-figures.md) |
| SPH projection scheduling, smoothing lengths and zooms | [Bins](../../pynbodyext/calculate/bins/README.md), [benchmarks](../../benchmarks/README.md) | [ADR-057](../adr/0057-compatible-sph-execution.md) |
| Native kernels and array ownership | [C++ guide](../../cpp/README.md), [array tests](../../tests/test_gravity_views.py) | [Particle measurements](../adr/0034-particle-measurement-kernels.md), [projections](../adr/0035-projection-kernels.md), [deposition](../adr/0036-deposition-and-catalogue-reductions.md), [binning and gravity](../adr/0037-bin-assignment-and-direct-gravity.md), [buffer ownership](../adr/0038-native-array-ownership.md) |
| Centre-sampled SPH | [Pair builder](../../cpp/image/scatter.cpp), [shared slabs](../../tests/test_sph_multifield.py) | [ADR-058](../adr/0058-centre-sampled-sph.md) |

## Reproduce a scientific result

- Start with the [measurement and replay checks](measurement-replay.md) for a physical control, execution order and pinned versions. Each area links to its decision and focused tests.
- Before interpreting a new TNG50 timeline, compare the main branch, missing points and pinned versions with an independently checked cutout. [TASK-0006](../work/INDEX.md) tracks this validation. See [SubLink and overlap](../adr/0026-particle-overlap-and-sublink.md) and [timelines and batches](../adr/0027-study-timeline-and-batches.md).
- Before reusing older results, check [gas fields in family views](../adr/0030-filter-family-views.md), [nondefault gravity settings](https://github.com/wx-ys/pynbody-extras/pull/63) and [input revisions](../adr/0062-scientific-consistency.md). Keep pinned observations. If a reader rejects an old schema or the cache identity is uncertain, remeasure from the original inputs in a new database. See [support boundaries](../adr/0068-scientific-inputs.md#support-boundaries).

## Superseded designs

- [ADR-059](../adr/0059-progressive-disclosure.md) and [ADR-060](../adr/0060-packaged-disclosure.md) document the former topic and action menus. For installed tools, filter by `kind` and `system` using the [current reader](../agent/disclosure.md).
- [ADR-061](../adr/0061-scientific-source-layout.md), [ADR-065](../adr/0065-host-extensions.md) and [ADR-066](../adr/0066-explicit-calculators.md) explain the package reorganization. [ADR-067](../adr/0067-framework-boundaries.md) retired the compatibility paths. [ADR-068](../adr/0068-scientific-inputs.md) lists the retired readers and binary interfaces.

## Database design history

| Review | Decisions and implementation |
| --- | --- |
| [Calculation, persistence and discovery](calculator-data-2026-12-12.md) | [Result stores](../../pynbodyext/calculate/store/README.md) and [current database guide](../database.md) |
| [Particle membership and output queries](database-member-queries-2026-11-19.md) | [Six acceptance stages in Chinese](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/design/2026-11-19-pipeline-membership-and-result-queries-plan.zh-CN.md), [ADR-024](../adr/0024-saved-members-and-output-discovery.md) |
| [Studies and detached tables](database-study-2026-11-16.md) | [ADR-021](../adr/0021-database-studies-and-detached-tables.md) and [PR #56](https://github.com/wx-ys/pynbody-extras/pull/56) cover reuse, failed cells and reopening |
| [Database user interface](database-ux-2026-11-14.md) | [ADR-020](../adr/0020-database-user-interface.md), [PR #55](https://github.com/wx-ys/pynbody-extras/pull/55) for FEAT-0013–0017 and the [user guide](../database.md) |

## Earlier decisions

The [V1 design](v1-2026-11-09.md), [contract review](implementation-approval.md) and
[packaging proposal](packaging-decision.md) preserve the original constraints.
The [installation checks](installation-matrix.md) link to the original two-package matrix. Use the [history index](../history/README.md) to recover delivery records.
