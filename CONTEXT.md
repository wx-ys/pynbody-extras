# Vocabulary and architecture contracts

[简体中文](CONTEXT.zh-CN.md) · [Package map](pynbodyext/README.md) · [Test guide](tests/README.md)

This glossary defines the terms shared by calculators and result stores.
The [design index](docs/design/README.md) separates implementation records,
historical reviews and proposals. Use this glossary, accepted ADRs and the
corresponding tests for current behavior. The Workspace/Artifact rebuild
remains a historical alternative.

Read the applicable row and invariants. [Locate consumers and tests](docs/agent/locate.md) for the symbol you change.

## Shared vocabulary and reading paths

The [package map](pynbodyext/README.md) links each task to a short guide.
Use the following detailed contracts only for the layers you change.

| Concept | Owner and boundary | Detailed contracts |
| --- | --- | --- |
| Live particles | pynbody owns snapshot data, views, arrays, units and field dependencies. Opt-in readers and local fields share the same particle space. | [Snapshots](pynbodyext/snapshots/README.md) · [ADR-080](docs/adr/0080-snapshot-boundary.md) |
| Calculator DAG | EvalEngine evaluates nodes and produces a Result. A CalculatorSignature identifies the recipe using its full hash. | [Nodes, transformations, observations, bins and display](pynbodyext/calculate/REFERENCE.md) |
| Pipeline and postprocessing | Pipeline shares selection and execution scopes. A Postprocessor reads a single source value. A Post accepts a measured value or binds a graph. | [Extension roles](docs/agent/implementation.md) |
| Particle histories | A timeline retains gap reasons and receipts. Validate identity, sampling coverage and physical validity independently. | [Local contracts](pynbodyext/analysis/AGENTS.md) |
| ResultStore | A typed sim_signature and the calculator hash identify the current pointer. RecordRef can pin an immutable version. ValueCodec owns the encoded payload. | [Identity, persistence and replay](pynbodyext/calculate/store/REFERENCE.md) |
| SQL backend | A per-engine SQLBackend governs connection policy, snapshots, registration, DDL and writes. SQLite paths and PostgreSQL URLs share one Database API. | [Backend extension points](pynbodyext/sql/AGENTS.md) |
| AnalysisRepository | DataObject identifies an input. A Selection captures membership. A Run tracks one invocation. ResultLink associates its pinned result. The repository owns loader and store bindings. | [ORM, loaders, jobs and recorded studies](pynbodyext/orm/REFERENCE.md) |
| Database | Coordinates manual, auto and refresh calls. Particle IO stays outside write transactions. Payload and metadata commits are independent. Recovery requires a pinned receipt. | [Input handles, catalogues, members and recovery](pynbodyext/database/REFERENCE.md) |
| Study | A frozen definition fixes exact objects and ordered calculations. StudyTable is a detached observation with pinned references. SubLink pointers define tree topology independently of catalogue membership. | [Studies, timelines and particle reuse](pynbodyext/database/REFERENCE.md#database-studies-adr-021) |
| ImageData | A 2-D image uses row y, column x. A typed bin grid uses x, y. The image adapter owns conversion. | [Geometry, operations and display](pynbodyext/plot/image/REFERENCE.md) |
| Scene and Observation | A scene adapts a measured value or Calculator. A fixed View defines named scientific maps and optional linear bands. A saved Observation retains the camera and transfer settings. | [Visualization and file storage](pynbodyext/viz/README.md) |

[ADR-032](docs/adr/0032-flat-packages-and-sql-backends.md) records the import
migration. The calculation package, scientific modules and detached tables can
run without SQLAlchemy. Database and StudyTable remain lazy root exports.

## Distribution ownership (ADR-019)

`pynbodyext-core` is the root distribution and sole owner of all `pynbodyext/**`
Python, native and CSS files, including optional ORM code. `pynbodyext` is the
metadata-only full workspace member in `packages/pynbodyext`; it requires exactly
the same core version and SQLAlchemy >=2.0. Both retain image/store/postgres/dev/bench/gpu
extras; full forwards each extra to the exact core version. Imports remain
`pynbodyext.*`. A fresh core installation calculates without SQLAlchemy.

`pynbodyext/__init__.py:__version__` is the only authored version. After editing it,
run `python scripts/sync_distribution_versions.py`, then `uv lock`; rebuild both
projects together. The generated full metadata is self-contained in its sdist.
uv can omit a version field for the dynamic editable core in its lock; built
METADATA supplies the actual version, which must match full's exact requirement.
`make check` validates synchronization; [`test_installation_contract.py`](tests/test_installation_contract.py)
checks metadata and actual sdists. See the [installation matrix](docs/design/installation-matrix.md)
for observed platform results and the required old-distribution migration order.
Run invocation context records both distribution versions independently: the
code owner `pynbodyext-core` and the full metadata package `pynbodyext`; a missing
distribution is null rather than inferred from the other installed package.

## Architecture invariants (each one is a test)

[Architecture and ownership](docs/design/architecture.md) maps concepts to
implementation sites, lifetimes and verification. Run `python tests/import_graph.py --cycles`
for cyclic groups or use `python tests/import_graph.py --eager` for the explicit startup graph.

These are the rules a change has to keep, and the test that says so.  When a rule
gets in the way, change the rule deliberately and record the decision rather than
working around it silently.

| Invariant | Test |
|-----------|------|
| A `calculate` module imports only from its own layer or lower layers | [`test_layering_contract.py`](tests/test_layering_contract.py) |
| Any package module imports only from its own layer or a lower one, and every module has a declared layer | [`test_package_layers_contract.py`](tests/test_package_layers_contract.py) |
| Startup imports are acyclic. Each directed edge in a deferred cycle is recorded. Optional SQLAlchemy, pandas and PowerBin imports respect their loading boundaries | [`test_package_layers_contract.py`](tests/test_package_layers_contract.py) |
| AnalysisRepository owns store and loader dictionaries. Database delegates binding | [`test_package_layers_contract.py`](tests/test_package_layers_contract.py), [`test_particle_cache.py`](tests/test_particle_cache.py) |
| Typed replay metadata and receipt lookup obey ADR-006, including signed floating zero and pending writes | [`test_selection_reads.py`](tests/test_selection_reads.py), [`test_study_receipt_reads.py`](tests/test_study_receipt_reads.py), [`test_database_result_queries.py`](tests/test_database_result_queries.py) |
| SQL batches respect the current connection limit and preserve the caller’s transaction | [`test_database_bind_limits.py`](tests/test_database_bind_limits.py) |
| Both card styles use one block dispatcher. The styles retain separate tag and escaping policies | [`test_display_styles.py`](tests/test_display_styles.py) |
| Image methods orient binned masks by type, including square grids. Named scales match the artist and its color bar | [`test_plot_image_bins.py`](tests/test_plot_image_bins.py), [`test_plot_image_logscale.py`](tests/test_plot_image_logscale.py), [`test_plot_image_compose.py`](tests/test_plot_image_compose.py) |
| `imaging` and `plot` never import calculators at runtime. Only explicit display can reach `plot._adapters` from `imaging._display` | [Layer rules](tests/test_package_layers_contract.py), [annotation bridge](tests/test_image_boundary_contract.py) |
| Importing `viz`, measuring a scalar map and processing its pixels leave Matplotlib unloaded. A display zoom never requests new samples | [Cold import](tests/test_imaging_boundaries.py), [panels](tests/test_viz_panels.py), [ADR-056](docs/adr/0056-simulation-imaging-and-figures.md) |
| `bins/` reaches `pynbodyext.plot` only inside functions, so the calculator import stays matplotlib-free | [`test_bins_import_weight.py`](tests/test_bins_import_weight.py) |
| Only `bins/_sph/_pynbody_render.py` calls `pynbody.sph._render`, against a pinned upstream signature | [`test_pynbody_render_contract.py`](tests/test_pynbody_render_contract.py) |
| Every node kind encodes, decodes and prints — and the encoder's kinds are exactly the printers' handlers | [`test_signature_roundtrip.py`](tests/test_signature_roundtrip.py), [`test_calculate_contract.py`](tests/test_calculate_contract.py) |
| Run options are declared once, and a misspelt override fails by name | [`test_calculate_contract.py`](tests/test_calculate_contract.py) |
| The three tree renderers (dependency, node, execution) share one walker and one truncation wording | [`test_calculate_render.py`](tests/test_calculate_render.py) |
| SubLink imports independently, durable recipe names retain their keys and both SQL backends preserve receipts and read snapshots | [`test_flat_packages.py`](tests/test_flat_packages.py), [`test_sql_backends.py`](tests/test_sql_backends.py), [`test_sql_workflows.py`](tests/test_sql_workflows.py) |
| Both languages reach every package guide and the measurement indexes agree with the source | [`test_package_guides.py`](tests/test_package_guides.py) |
