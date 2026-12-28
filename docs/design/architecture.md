# Architecture and ownership

[中文](architecture.zh-CN.md) · [Design records](README.md) · [Package map](../../pynbodyext/README.md) · [Contracts](../../CONTEXT.md)

To reproduce a figure, identify the input, calculator signature, result version
and output path before choosing a display style. To remeasure, check particle
membership and the coordinate frame, then run the calculator through
`EvalEngine`. Browsing catalogue metadata, result summaries or tree topology
does not require particle data.

[Visualization](../../pynbodyext/viz/README.md) assembles arrays, volume
measurements and existing Calculator nodes. The observation Post owns the
signed request. The database stores small field descriptions in result
summaries. The optional HDF5 codec owns file access at the store boundary.
See [ADR-045](../adr/0045-visualization-and-field-storage.md).

## Dependency graph

The diagrams show selected direct imports grouped by subsystem. Arrows point
from the caller to its dependency. Dashed arrows mark the lazy root exports
and the single display adapter. The second diagram includes function-local
imports. [ADR-056](../adr/0056-simulation-imaging-and-figures.md) separates
numeric measurements from Matplotlib. For scalar observations `viz` loads
the drawing layer only when requested.

```mermaid
flowchart TD
    Root["pynbodyext"] --> Log["log"]
    Root -.-> DB["Database"]
    Root -.-> Study["StudyTable"]
    Root -.-> Disclosure["disclose"]
    DB --> ORM["ORM"]
    DB --> SQL["sql"]
    ORM --> SQL
    SQL --> Store["ResultStore"]
    DB --> Study
    DB --> Runtime["Runtime"]
    DB --> Store
    DB --> Tree["SubLink"]
    ORM --> Runtime
    ORM --> Store
    Study --> Store
    Runtime --> Store
    Store --> Sig["Result and signature"]
```

```mermaid
flowchart TD
    Transforms["transforms"] --> API["calculate"]
    API --> Routes["_routes"]
    Properties["properties"] --> Routes
    Filters["filters"] --> Nodes["calculate.nodes"]
    Extensions["extensions"] --> Nodes
    Extensions --> Bins["calculate.bins"]
    Bins --> Assembly["_assembly"]
    Assembly --> Wiring["_wiring"]
    Assembly --> Routes
    Bins --> Nodes
    Bins --> Image["imaging.image"]
    Bins --> Volume["imaging.volume"]
    Viz["viz"] --> Bins
    Viz --> Panels["plot.panels"]
    Panels --> Drawing["plot.image"]
    Drawing --> Image
    Image --> Display["imaging._display"]
    Display -.-> Adapter["plot._adapters"]
    Adapter --> Drawing
    Bins --> Gravity["gravity"]
    Nodes --> Runtime["Runtime"]
    Gravity --> Native["_native"]
    Bins --> Kernels["kernels"]
    Kernels --> Native
```

Run the [import scanner](../../tests/import_graph.py) from the repository root
for the current adjacency lists and cyclic groups. The default includes function
bodies. `--eager` excludes them. The edge lists include external dependencies
while the cycle checks cover only the scanned Python modules.

```sh
python tests/import_graph.py
python tests/import_graph.py --eager
python tests/import_graph.py --cycles
python tests/import_graph.py --eager --cycles
python -m pytest tests/test_package_layers_contract.py tests/test_layering_contract.py tests/test_flat_packages.py
```

The [package rules](../../tests/test_package_layers_contract.py) require an
acyclic startup graph and track every directed edge in a deferred cycle.
Remove obsolete edges from the inventory when breaking a cycle.
[Calculator layers](../../tests/test_layering_contract.py) have a stricter order.
The scanner resolves named submodules, lazy root names and standard
`TYPE_CHECKING` guards. It follows both branches of unknown conditions.
Check dynamic imports, plugin callbacks, implicit package initialization and
native symbols in fresh interpreters with core and full installations.

[ADR-029](../adr/0029-implementation-ownership.md) records how responsibilities
were assigned. [ADR-031](../adr/0031-replay-and-display-boundaries.md) covers
replay and display. [ADR-032](../adr/0032-flat-packages-and-sql-backends.md)
moved execution to `calculate/runtime/engine.py` and shared receipt types to
`database/_receipts.py`, removing two cycles present at `0f48836`.

[Result traversal](../../pynbodyext/calculate/result/query.py) reads the
supplied graph. The model registers its annotation names for runtime inspection.
[Value encoding](../../pynbodyext/calculate/result/_encoding.py) supplies both
stored signatures and labels. A live label uses the calculator class directly.
A saved recipe can still display its explicit arguments when its class is unavailable.
See [result boundary tests](../../tests/test_result_boundaries.py).

[ADR-079](../adr/0079-local-contracts.md) assigns collection construction to Database.
Members and results share ordered matches. Persistence consumes the captured producer address.
Run `python tests/import_graph.py --private-base origin/main` to compare private names and modules
across packages in changed files. The guard covers local imports and module aliases, grandfathering
existing edges and named internal contracts. Check dynamic calls and instance attributes against
[locator results](../agent/locate.md) and integration tests.

## Find the implementation and its tests

Package paths start under `pynbodyext/`. Build, native and script paths start
at the repository root. The test links open the corresponding pytest modules.

| Change | Source files | First tests |
| --- | --- | --- |
| Load particles and derive gas fields | [snapshots/](../../pynbodyext/snapshots/README.md), [boundary and audit](../adr/0080-snapshot-boundary.md) | [native reads](../../tests/test_arepo_snapshot.py), [fields](../../tests/test_snapshot_fields.py) |
| Define a particle measurement or reduction | [extensions/properties/](../../pynbodyext/extensions/properties/), [extensions/postprocessors/](../../pynbodyext/extensions/postprocessors/), [public exports](../../pynbodyext/properties/) | [property_providers](../../tests/test_property_providers.py) |
| Select particles and transform a frame | [filters/filt.py](../../pynbodyext/filters/filt.py), [transforms/](../../pynbodyext/transforms/), [calculate/nodes/pipeline.py](../../pynbodyext/calculate/nodes/pipeline.py) | [calculate_contract](../../tests/test_calculate_contract.py) |
| Load a family of extensions | [host declarations](../../pynbodyext/_wiring.py), [loader](../../pynbodyext/_assembly.py), [providers](../../pynbodyext/extensions/README.md) | [extension_discovery](../../tests/test_extension_discovery.py), [host_lifecycle](../../tests/test_host_lifecycle.py) |
| Publish or read the tool catalogue | [release builder](../../scripts/build_disclosure.py), [installed reader](../../pynbodyext/_disclosure.py) | [flat_discovery](../../tests/test_flat_discovery.py), [disclosure](../../tests/test_disclosure.py) |
| Resolve parameters and dependency scopes | [calculate/params/](../../pynbodyext/calculate/params/), [calculate/nodes/parameter_state.py](../../pynbodyext/calculate/nodes/parameter_state.py), [calculate/nodes/runtime_base.py](../../pynbodyext/calculate/nodes/runtime_base.py) | [calculate_params](../../tests/test_calculate_params.py), [pipeline_branch_scopes](../../tests/test_pipeline_branch_scopes.py) |
| Register types, encode signatures and reconstruct recipes | [calculate/interfaces.py](../../pynbodyext/calculate/interfaces.py), [calculate/result/signature.py](../../pynbodyext/calculate/result/signature.py), [calculate/nodes/serde.py](../../pynbodyext/calculate/nodes/serde.py), [calculate/nodes/recipes.py](../../pynbodyext/calculate/nodes/recipes.py) | [signature_roundtrip](../../tests/test_signature_roundtrip.py), [readable_keys](../../tests/test_readable_keys.py) |
| Execute, observe and restore the particle frame | [calculate/runtime/engine.py](../../pynbodyext/calculate/runtime/engine.py), [calculate/runtime/scopes.py](../../pynbodyext/calculate/runtime/scopes.py), [calculate/runtime/transform_scope.py](../../pynbodyext/calculate/runtime/transform_scope.py), [calculate/runtime/selection_observations.py](../../pynbodyext/calculate/runtime/selection_observations.py) | [pipeline_scope_versions](../../tests/test_pipeline_scope_versions.py), [selection_observations](../../tests/test_selection_observations.py) |
| Measure a live grid and archive selected fields | [calculate/bins/query.py](../../pynbodyext/calculate/bins/query.py), [calculate/bins/executor.py](../../pynbodyext/calculate/bins/executor.py), [calculate/bins/extensions.py](../../pynbodyext/calculate/bins/extensions.py), [calculate/bins/archive.py](../../pynbodyext/calculate/bins/archive.py) | [bin_extensions](../../tests/test_bin_extensions.py), [saved_bins](../../tests/test_saved_bins.py) |
| Adapt the upstream SPH renderer | [calculate/bins/_sph/_pynbody_render.py](../../pynbodyext/calculate/bins/_sph/_pynbody_render.py), [calculate/bins/sph_render.py](../../pynbodyext/calculate/bins/sph_render.py) | [pynbody_render_contract](../../tests/test_pynbody_render_contract.py), [bins_sph_render](../../tests/test_bins_sph_render.py) |
| Relate an input to a version and encode its value | [calculate/runtime/logical_identity.py](../../pynbodyext/calculate/runtime/logical_identity.py), [calculate/runtime/persistence.py](../../pynbodyext/calculate/runtime/persistence.py), [calculate/store/identity.py](../../pynbodyext/calculate/store/identity.py), [calculate/store/base.py](../../pynbodyext/calculate/store/base.py), [calculate/store/codec.py](../../pynbodyext/calculate/store/codec.py) | [sim_identity_store](../../tests/test_sim_identity_store.py), [result_versions](../../tests/test_result_versions.py) |
| Choose a SQL dialect and publish the current pointer | [sql/base.py](../../pynbodyext/sql/base.py), [sql/backends.py](../../pynbodyext/sql/backends.py), [sql/store.py](../../pynbodyext/sql/store.py) | [sql_backends](../../tests/test_sql_backends.py), [sql_workflows](../../tests/test_sql_workflows.py) |
| Bind loaders and stores, record runs and pinned links | [orm/repository.py](../../pynbodyext/orm/repository.py), [orm/models.py](../../pynbodyext/orm/models.py), [orm/loading.py](../../pynbodyext/orm/loading.py), [orm/selections.py](../../pynbodyext/orm/selections.py), [orm/environment.py](../../pynbodyext/orm/environment.py) | [orm_associations](../../tests/test_orm_associations.py), [orm_selections](../../tests/test_orm_selections.py) |
| Save, browse or recover an exact version | [database/database.py](../../pynbodyext/database/database.py), [database/objects.py](../../pynbodyext/database/objects.py), [database/_receipts.py](../../pynbodyext/database/_receipts.py) | [database](../../tests/test_database.py), [database_member_recovery](../../tests/test_database_member_recovery.py) |
| Page through metadata on one connection | [database/_query_batch.py](../../pynbodyext/database/_query_batch.py), [database/result_queries.py](../../pynbodyext/database/result_queries.py) | [database_bind_limits](../../tests/test_database_bind_limits.py), [study_receipt_reads](../../tests/test_study_receipt_reads.py) |
| Match catalogue objects to observed particle sets and outputs | [database/catalogues.py](../../pynbodyext/database/catalogues.py), [database/members.py](../../pynbodyext/database/members.py), [database/member_storage.py](../../pynbodyext/database/member_storage.py), [database/recipe_queries.py](../../pynbodyext/database/recipe_queries.py), [database/result_queries.py](../../pynbodyext/database/result_queries.py) | [database_catalogues](../../tests/test_database_catalogues.py), [database_result_queries](../../tests/test_database_result_queries.py) |
| Trace a main branch and freeze a study | [_sublink_io.py](../../pynbodyext/_sublink_io.py), [sublink.py](../../pynbodyext/sublink.py), [database/trees.py](../../pynbodyext/database/trees.py), [database/study.py](../../pynbodyext/database/study.py), [calculate/study/](../../pynbodyext/calculate/study/) | [branch_study](../../tests/test_branch_study.py), [study_batches](../../tests/test_study_batches.py) |
| Render notebook cards and align pixels | [calculate/display.py](../../pynbodyext/calculate/display.py), [calculate/display.css](../../pynbodyext/calculate/display.css), [imaging/image/data.py](../../pynbodyext/imaging/image/data.py), [imaging/image/_arrays.py](../../pynbodyext/imaging/image/_arrays.py), [plot/image/display.py](../../pynbodyext/plot/image/display.py) | [display_styles](../../tests/test_display_styles.py), [plot_image_bins](../../tests/test_plot_image_bins.py), [plot_image_logscale](../../tests/test_plot_image_logscale.py) |
| Convert gravity inputs and dispatch native kernels | [gravity/pyn_gravity.py](../../pynbodyext/gravity/pyn_gravity.py), [gravity/base.py](../../pynbodyext/gravity/base.py), [cpp/bindings/module.cpp](../../cpp/bindings/module.cpp), [cpp/measurements/](../../cpp/measurements/) | [pyn_gravity](../../tests/test_pyn_gravity.py), [gravity_views](../../tests/test_gravity_views.py), [grid_projection_native](../../tests/test_grid_projection_native.py) |
| Configure logging and optional dependencies | [log.py](../../pynbodyext/log.py), [util/deps.py](../../pynbodyext/util/deps.py), [util/_type.py](../../pynbodyext/util/_type.py) | [native_availability](../../tests/test_native_availability.py), [bins_import_weight](../../tests/test_bins_import_weight.py) |
| Build and synchronize both distributions | [__init__.py](../../pynbodyext/__init__.py), [pyproject.toml](../../pyproject.toml), [setup.py](../../setup.py), [scripts/sync_distribution_versions.py](../../scripts/sync_distribution_versions.py) | [installation_contract](../../tests/test_installation_contract.py), [native_build_flags](../../tests/test_native_build_flags.py) |
| Allocate work items and render the index | [scripts/work_items.py](../../scripts/work_items.py), [scripts/render_index.py](../../scripts/render_index.py), [scripts/check_docs.py](../../scripts/check_docs.py) | [docs_work_items](../../tests/test_docs_work_items.py) |

### Check the boundary before changing it

- Persistent keys use the full calculator signature hash. [Signature payloads](../adr/0064-recipe-snapshots.md) are read-only. Use `signature.as_dict()` for an editable copy. Reconstruction requires a constructible recipe and resolvable types. Keep input identity, particle order digest, version and value encoding separate. [External references](../../pynbodyext/calculate/store/external.py) store a description of the file.
- [Pipeline scopes](../adr/0022-pipeline-transform-scopes.md) and [selection observations](../adr/0023-selection-observations.md) define when a branch can borrow arrays and how to restore a frame on failure. The [bin guide](../../pynbodyext/calculate/bins/README.md) explains which measurements require live particles.
- In a caller's transaction, `AnalysisRepository._get_input_in` loads the identity hierarchy. Use `get_input` for detached access to locations. See the [replay and rollback tests](../../tests/test_selection_reads.py).
- `Catalogues._default` selects a preferred catalogue. Registration and replay share `_keys_match_membership` while retaining separate format checks. A catalogue host, a set of particles and a tree ancestor each have their own identity. Missing timeline points carry reasons and have no calculation cells.
- An adaptive solver can mutate its own working arrays. Check [weight isolation](../../tests/test_plot_image_adaptive.py) and [channel broadcasting](../../tests/test_plot_image_compose.py). The [image boundary](../../tests/test_package_layers_contract.py) permits calculator types only in annotations.
- Python owns selection and units. See the [native guide](../../cpp/README.md) for the separate gravity, SPH scattering and measurement kernels and the [C++ gravity tests](../../cpp/gravity/tests/test_core.cpp).

### Scientific source layout

[Host extensions](../../pynbodyext/extensions/AGENTS.md) declare operations and share input
checks. [Numerical kernels](../../pynbodyext/kernels/README.md) receive values without
importing a calculator. [Products](../../pynbodyext/products/README.md) handle file layouts.
[Analysis](../../pynbodyext/analysis/README.md) combines histories and measured values.
[Properties](../../pynbodyext/properties/README.md) exposes selected names on demand.

The [loader](../../pynbodyext/_assembly.py) discovers six host families on first use.
Import independent calculators explicitly. [ADR-067](../adr/0067-framework-boundaries.md)
and [ADR-068](../adr/0068-scientific-inputs.md) describe the current import, input
and replay rules. The [installed reader](../agent/disclosure.md) uses a separate
English catalogue built at release time. Registering a provider changes live lookups
only. See [ADR-069](../adr/0069-flat-disclosure.md).

## State lifetime

| Lifetime | Owner | When to refresh or release |
| --- | --- | --- |
| Process | Type and annotation registries, ImageData operations, log styles and native probes | Isolate global test settings. Distinguish missing dependencies from broken binaries. |
| Context | `DATABASE_CONTEXT`, display style, runtime and diagnostics stacks, pending saves, particle cache | Restore context variables on exit. Avoid concurrent use of the same mutable snapshot. |
| Execution | EvalEngine, dependencies, transforms and result tree | Restore the frame on exit. A failed restoration prevents later branches from running. |
| Live grid | Query cache, selection path and derived fields | Invalidate affected entries when the measure changes. Recompute after particle edits. SavedBins uses only archived values. |
| Database operation | Validated selections, catalogue bindings, prefetched relations | Revalidate in each independent transaction. Keep only necessary identifiers on handles. |
| One receipt in a result query | `ResultDiscovery._query` caches whether identical context JSON matches the condition | Discard the booleans with the receipt. Keep expanded particle lists out of the cache. |
| One composite image | `imshow_compose` shares each layer's named normalization with its color bar | Resolve names on each draw. Explicit normalization objects remain caller-owned. |
| Database instance | Engine, ORM bindings, live catalogue adapters and study bindings | Rebind on reopen. The serial `db.particle_cache()` scope holds one root, isolates fields on access and releases it on exit. |
| Persistent data | ORM associations, result versions, current pointers, study definitions and exported references | Refresh advances the pointer. Prior receipts stay pinned. Validate locations, revisions and membership separately. |

## Operations and parallel work

- The library offers notebooks, matplotlib and optional SQL storage. Read-only mode, database UUIDs and input ownership constrain access. Recipe reconstruction and custom loaders require trusted project code. Keep credentials and machine-specific paths out of recipes.
- Direct SQLAlchemy imports belong in `sql`, `orm` and `database`. The `postgres` extra provides psycopg 3. pandas and PowerBin load on demand. [Database](../../pynbodyext/database/README.md) coordinates `manual`, `auto` and `refresh`. Keep the exact receipt and original error for explicit recovery. Failed loads stay out of the cache.
- Use Run for invocation history, summaries for value metadata, [diagnostics](../../pynbodyext/calculate/diagnostics/) for execution traces and timing, and logs for local output.
- Give each worktree one scope. Reserve IDs through the [work process](../README.md). Edit local declarations first. Regenerate routes, inventories and indexes from the combined source at integration.
- `PYNBODYEXT_OPENMP` and `LIBOMP_PREFIX` control native builds. `OMP_NUM_THREADS`, `MPLBACKEND` and `PYTHONUTF8` configure test runs. Use `uv.lock` for reproducibility.
- Run focused tests, then `make check`. Run `make test-all` for data paths, native code or public behavior and `make cpp-test` for native gravity. Use [benchmarks](../../benchmarks/README.md) for performance trends and tests for query counts and numerical equivalence.

## Continuous integration

The [workflow](../../.github/workflows/compatibility.yml) runs P0 and P1 in parallel on each pull request. A new revision cancels the previous run for that PR. Manual runs default to P2. Select P3 for release checks or `both` to run P2 and P3 together. SQLite comparisons remain opt-in.

| Tier | Environment | Coverage |
| --- | --- | --- |
| P0 | Ubuntu, Python 3.11–3.14 | Install dependencies only, check imports, collect the suite and run focused calculator and signature tests. Native-only modules wait for P1 and P2. |
| P1 | Ubuntu, Python 3.11 | Check the lock, native build, distribution metadata, Ruff, mypy, documentation, catalogue and fast tests. |
| P2 | Ubuntu 3.11, Windows 3.14, macOS 3.13 | Exercise isolated core installs and all non-data tests. Upload test results and SQLite measurements. |
| P3 | Ubuntu 3.11, Mondays at 02:23 UTC or on demand | Run all markers with pandas and Gadget/AREPO snapshots. Check PostgreSQL 17 and both installed distributions independently. |
