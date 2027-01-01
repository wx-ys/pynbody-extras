# Repository contracts

[Overview](README.md) · [Maintenance](AGENTS.md) · [Shared vocabulary](../../CONTEXT.md)

## ORM associations (`pynbodyext.orm`)

An explicitly imported layer above `calculate`, with SQLAlchemy 2 models and an
`AnalysisRepository`. Importing/running pure calculators does not import this
package or require SQLAlchemy. Install the full distribution or use the `store` or
`postgres` extra on pynbodyext-core.

- **Simulation / Timestep** — logical project/simulation and timestep hierarchy.
  `Simulation.logical_id` is the provider's simulation_id;
  `Timestep.logical_id` is its timestep_id. Database PKs do not replace these IDs.
- **DataObject** — exact configured logical root/view identity, including optional
  revision, loader and any halo/subset suffix. Views link to their root input.
  Direct repositories accept only logical identities by default; the Database
  opts into stable path identities with nullable timestep membership (ADR-020).
  Session identities are never promoted.
- **DataLocation** — root input URI metadata. Aliases and historical reuse of a
  location by different revisions are allowed. Explicit loader bindings can load
  local absolute paths/prefixes for registered roots (ADR-010); no fingerprinting.
- **Catalogue** — scientific catalogue metadata for a validated snapshot root.
  Its canonical typed identity includes that root's logical signature plus
  `catalogue_id`, `finder`, optional `revision` and `loader_id`; None revision is
  a real identity component, independent of the root data revision. Registration
  requires no loader binding or location and performs no snapshot/payload IO.
- **CatalogueObject** — halo/subhalo metadata unique by catalogue, kind and
  `typed_object_key`. Built-in string/int/bool/finite float keys use
  `sim_identity_key`: `1`, `"1"`, `True` and `1.0` differ; signed floating zeros
  agree. Only subhalos may have a host, which must be a halo in the same catalogue;
  an unknown host can remain None. Physical hosts do not change `DataObject.parent`
  or existing snapshot-view/provider signatures and do not imply loadable objects.
- **Selection / SelectionSpec** — a versioned root-relative replay definition
  (`indices`, named `family`, or stable constructible FilterBase signature), kept
  separately from its materialized view DataObject. Registration requires a
  validated untransformed LoadedInput root and materializes once; expected_count
  records the ROOT particle count. Canonical descriptors distinguish definitions
  even when they select the same view. Indices are strict built-in integer lists,
  ordered and duplicate-preserving within root family-block ordering; cross-block
  reordering/interleaving raises ValueError without sorting. For a dm=2/star=2
  root, `[1,0,1,3,2,3]` is preserved, while `[3,1,3,0]` is rejected. This approved
  limit follows pynbody's contiguous-family views. Bounds and family presence are explicit.
  Filters run through the existing DAG in original coordinates without persistent
  mask caching; scoped transforms are rejected and root identity is checked again
  after evaluation. See ADR-016.
- **Recipe** — the existing stable CalculatorSignature hash and JSON DAG. ORM
  records the recipe; it does not implement a second graph or execution engine.
- **Run** — one invocation, with input/recipe FKs, named result backend, wall-clock
  start/end, status (`running`, `succeeded`, `failed`), error details and nullable
  `reused`. Cache hits also get separate Run records. Failed is terminal; retry
  means a new Run. Manual recovery may leave reuse unknown. `execution_context`
  is a versioned JSON snapshot committed with the initial running row, before
  loading/calculation: Python and installed pynbodyext/NumPy/pynbody versions,
  already-loaded native module information, selected URI and logical
  loader_id/revision, plus explicit `tool_versions` and `random_seed`. Missing
  package/native version information is null; collection never imports native.
  Native null means no loaded-module information was observed, not unavailable.
  This is the invocation environment, including on cache hits; the pinned
  payload's producer environment remains unknown. `execution_context` returns a
  fresh decoded copy with no setter, and repository finalization/recovery never
  rewrites it. Caller-owned direct session writes remain caller responsibility.
- **ResultLink** — one root output's pinned RecordRef JSON and result-store schema,
  associated with a Run. The backend name lives on Run. Arrays/named pipeline
  outputs remain in ResultStore; no payload copies in ORM.

```python
from pynbodyext.orm import AnalysisRepository
from pynbodyext.sql import SQLAlchemyResultStore

payloads = SQLAlchemyResultStore("sqlite:///payloads.sqlite")
repo = AnalysisRepository("sqlite:///metadata.sqlite", stores={"results": payloads})
recorded = repo.run(calc, sim, sim_identity=identity, store_name="results")
run_id = recorded.run.id
stored = repo.fetch_result(run_id)  # exact saved version, even after refresh
assert stored.store_ref == recorded.result.store_ref
```

`sim_identity` is the [configured logical provider](../calculate/store/REFERENCE.md#persistence-entry-points). Metadata
and payload commits are separate, even with a shared database URL: commit running,
execute/save/reuse, then commit status and result link together. Raised execution
or store errors are wrapped in `RunExecutionError` with run_id and original cause;
collected calculator errors return a failed RecordedRun and its Result. Metadata
finalization errors raise `RunPersistenceError` with run_id, result_ref and result
when available. A running record remains inspectable; a commit whose outcome is
uncertain must be checked before recovery.

After fixing the metadata failure, explicitly validate/attach the known receipt:

```python
issues = repo.audit()  # does not decode scientific payload values
candidates = repo.unlinked_versions(run_id)  # candidates, never automatic choices
recovered = repo.finish_run(run_id, known_ref)  # caller explicitly selects a receipt
```

`finish_run` checks input hierarchy, recipe, backend and pinned version; its status
transition and link insertion are atomic. Same-reference completion is idempotent;
conflicting terminal transitions fail. Unlinked means unreferenced by this metadata
repository under that store name, not globally orphaned or safe to delete. Audit
reports unfinished/missing/invalid associations; neither operation mutates payloads.
No automatic retry, attachment, GC or distributed exactly-once promise (ADR-009).

These recovery methods apply to independently created runs. `Database` marks its
runs in the execution context at creation. An existing save operation also
identifies older managed runs. Only the owning publication transaction can
complete them, using its exact receipt and reuse decision. For a shared SQL store
an independent run may link a version once publication is confirmed. Audit
reports premature successful associations as `pending_publication`.

`get_run` / `runs(input_id=..., recipe_hash=..., status=...)` load the immediate
input→timestep→simulation, recipe and result-link chain before closing their session.
For collection navigation/joins use `with repo.session() as session:` with the
exported mapped classes and ordinary SQLAlchemy `select`. Use an explicit transaction
for intentional ORM writes. SQLite foreign keys/unique constraints are enforced.
The repository does not scan all external store data or promise concurrency retries;
concurrent registration may raise a uniqueness conflict. SQLite and PostgreSQL share the tests in `tests/test_sql_workflows.py`.
Conditional UPDATE RETURNING needs SQLite 3.35+.
A complete particle-container hierarchy and RunStep remain later increments.
Versioned SubLink trees live in the Database layer (ADR-026).

`register_catalogue` / `get_catalogue` / `catalogues(root_input_id)` return detached
catalogue metadata with root, root parent and root timestep/simulation loaded.
`register_catalogue_object` / `get_catalogue_object` / `catalogue_objects` also load
the object's catalogue/root hierarchy and scalar host; collections and further
host relations require a caller-owned session. Lists order by primary key;
`kind=None` / `host_id=None` omit filters. Matching registration is idempotent;
conflicting host metadata fails without attaching, detaching or reparenting.
Unique/FK/check constraints protect stored keys, basic kind and halo-with-host
rules; same-catalogue halo-host and logical root validation belong to repository
methods, not a promise about arbitrary direct SQL writes. See ADR-015.

### Loading registered inputs

`AnalysisRepository(..., loaders={loader_id: callable})` copies explicit, trusted
project-code bindings. Each callable accepts a local absolute path/prefix and
returns a root `pynbody.snapshot.SimSnap`. Pre-bind parameters in project code;
reopen with equivalent bindings. There is no implicit default loader, persisted
callable, automatic configuration fingerprint or directory discovery. Changing
interpretation requires a new loader_id. Revision remains optional/manual.

```python
import pynbody
from pynbodyext.calculate import LogicalSnapshotIdentity
from pynbodyext.orm import AnalysisRepository

repo = AnalysisRepository(
    "sqlite:///metadata.sqlite",
    stores={"results": payloads},
    loaders={"default": pynbody.load},
)
data = repo.register_input(
    LogicalSnapshotIdentity("my-project", "simulation-A", "099"),
    location="/data/simulation-A/snapshot_099",
)
recorded = repo.run_input(calc, data.id, store_name="results")
assert recorded.run.input_location.uri == "/data/simulation-A/snapshot_099"
original = repo.fetch_result(recorded.run.id)

# Inspect or load independently, without creating a Run:
registered = repo.get_input(data.id)  # hierarchy, parent and locations are loaded
loaded = repo.load_input(data.id)
result = calc.run(loaded.sim, sim_identity=loaded.sim_identity, store=payloads)
```

`get_input` returns detached metadata with timestep/simulation, parent and locations
loaded. **LoadedInput** bundles `sim`, `input`, `location` and `sim_identity`; that
provider retains the existing view/transformation identity rules. A normalized
filename returned by the loader is bound to the registered logical identity;
this declares equivalence, not proof of file contents. Invalid roots, subviews,
missing/local-relative filenames and active external transformations are rejected.

With multiple locations pass `location_id=registered.locations[...].id` to either
loading entry point; no location is guessed and no failure switches to another
copy. Local absolute file paths and multipart prefixes are supported, without an
`isfile` precheck. Remote/relative locations can remain metadata but cannot load.
Registered halo/subset objects cannot be reconstructed from their index digests;
load_input remains root-only, including views with a Selection. Explicitly use
register_selection(loaded_root, SelectionSpec.indices([...])) and
load_selection(selection_id, location_id=...) to replay a saved definition.
Loading validates the root logical identity/revision and expected root count,
reconstructs the view, then requires its provider identity/index digest to match
the registered view. Different selections can share a view DataObject/cache key
without overwriting either definition. Count and index digest cannot detect
arbitrary same-count reordered/edited particles; maintain a revision or explicitly
refresh affected results with reuse=False. No automatic content fingerprint exists.

`run_input` validates input hierarchy, selected location ownership, bindings and
stable recipe before creating a Run. It then commits running **before loader IO**,
without holding a metadata transaction during loading/calculation. Loading or
returned-object validation errors are recorded as failed and raise
`RunExecutionError` with run_id and the original cause. Metadata failure follows
`RunPersistenceError` and explicit recovery, as above. `load_input` alone propagates
errors and creates no Run. Even cache hits load in this increment.

`run_selection` commits running before root loading or selector evaluation and
delegates the same execution/failure path as run_input, including on cache hits.
Run.input identifies the view; nullable Run.selection_id records the actual
definition. A root-owned input_location is allowed only through a validated
Selection matching that Run input. Merely having a DataObject.parent does not
permit a parent's location. Finalization, fetch, audit and explicit receipt
recovery validate the descriptor, root/view hierarchy and root location while
comparing the receipt against the VIEW identity and recipe. Audit never loads
snapshots or decodes scientific values. A metadata-link failure preserves the
pinned receipt through RunPersistenceError for explicit finish_run recovery.

`run`, `run_input`, `run_selection` and `begin_run` accept optional `execution_metadata`, validated
and JSON-copied before Run creation or execution. Its only keys are `tool_versions`
(string-to-string mapping, default `{}`) and `random_seed` (integer or null,
default null; booleans are rejected). This records a seed without setting RNG
state, changing signatures or changing cache keys. Invalid metadata raises
ValueError before loading/calculation. Unexpected collection or initial commit
errors also precede execution; a later loading/execution failure retains the
committed context through the normal failure/recovery path (ADR-012).

For selection runs the unchanged invocation-context schema records the selected
root URI and logical loader_id/revision; view identity stays on Run.input and the
pinned result reference. The context's URI is the selected DataLocation value, including a multipart prefix
when the loader returns a different normalized filename. Later edits to location
metadata or caller dictionaries do not alter earlier contexts. Direct `run` on a
caller-supplied snapshot and manual `begin_run` without a selected location record
URI null; they do not infer selection from a filename or registered alias. Logical
loader_id/revision can still be known. The schema is
`pynbodyext.orm.execution-context/v1`, with `scope="invocation"`; this increment
adds no payload-producer context, fingerprints, environment scanning or migration.

**Run.input_location_id / input_location** records the selected source relation;
existing `run(calc, sim, ...)` leaves it null because it did not perform a managed
load. This relation is not a historical copy of mutable DataLocation metadata.
Run queries eagerly load it; reference validation/audit check ownership. Binding
loaders never imports ORM into the calculator layer. No new dependency or legacy
schema migration is provided (ADR-010).

### Root-input job manifests

**JobSpec** (`orm/jobs.py`) is a frozen root recipe/address with strict schema
`pynbodyext.orm.job/v1` and exactly six JSON fields: `schema`,
`calculator_signature_text`, `input_id`, nullable `location_id`, `store_name`,
and `reuse`. IDs are positive built-in integers (never bool); store_name is a
nonempty built-in string and reuse is a built-in bool. IDs belong to the explicitly
supplied metadata repository; this format does not migrate IDs between databases.

```python
from pynbodyext.orm import JobSpec
from pynbodyext.properties import ParamSum  # explicit import registers the type

job = JobSpec.from_calculator(ParamSum("mass"), data.id, store_name="results")
manifest = job.to_json()
# In another process, reopen the same metadata repository and bind loaders/stores:
replayed = JobSpec.from_json(manifest).execute(repo)
```

Construction/`from_json` rejects unknown/missing/duplicate fields, unsupported
schemas, invalid built-in types and unstable/nonconstructible recipes. Before any
calculator constructor, the whole nested signature is checked against explicit
registered names/aliases; enum parameters require already-loaded Enum classes.
Recorded calculator versions must match their registered classes before any
constructor runs. Rebuilt recipe identity must match after normalizing registered
aliases and numerical equivalence; parameter drift fails before loading a snapshot.
An explicit alias is sufficient even when its class has no `signature_name`:
rebuilt canonical names are recognized only through a job-local mapping of the
already-vetted types, without registering those names globally. Incoming canonical
class paths still require explicit registration.
Project code must import/register required calculators first. A class-path-only
custom calculator is excluded even when importable. General signature decoding's
import fallback is unchanged; the job boundary never imports a manifest-selected
application module. General signature version warnings remain unchanged outside
JobSpec. Registered constructors and `from_signature_payload` are
trusted project code, so this is not a sandbox for hostile registered plugins.

Only default RunOptions are accepted across the graph, checked before signature
conversion can discard live options and again after reconstruction. The manifest
contains no loader/store objects, credentials, backend URL, callable, live snapshot
or executable pickle; scientific parameter strings are retained without secret
redaction. `execute(repo)` rechecks type availability and root-only input, then
delegates to `repo.run_input`. Missing bindings or invalid input/location fail
before loader IO, calculation or Run creation. Selections/views remain excluded
from v1, including those supported by the separate `run_selection` API.

The existing runner owns subsequent lifecycle/errors. Each execution creates a
new Run, even on a cache hit with the same pinned ref; `reuse=False` saves a new
version while prior references retain historical values. Loader/calculation/store
and metadata failures retain RunExecutionError/RunPersistenceError receipts and
explicit recovery. No new executor, automatic binding or migration (ADR-017).

### Serial recorded studies

**`run_study`** (`orm/study.py`) executes registered root-input IDs × an ordered
label-to-Calculator mapping through `repo.run_input`, input-major then mapping
order. IDs are unique positive built-in integers, never bool. Labels are unique
nonempty built-in strings; distinct labels can use the same calculator signature.
Optional `location_ids` maps requested roots to owned positive location IDs.
The whole request is checked read-only, including bindings, hierarchy, selected
locations, stable calculator signatures and existing Recipe payload conflicts,
before any Run, loader call or recipe write. Empty axes are valid after checking
the supplied request. Views/selections remain excluded, including those replayable
through `run_selection`. Live calculator options and stable nonconstructible
calculators are supported; JobSpec's reconstruction restrictions do not apply.

```python
from pynbodyext.orm import run_study, StudyReport

report = run_study(repo, [first.id, second.id], {"mass": mass_calculator}, "results",
                   errors="record")
cell = report.cell(first.id, "mass")
report.save("study.json")
restored = StudyReport.load("study.json")  # values/refs only; no backend or execution
```

**StudyCell / StudyReport** retain full requested input/typed-identity/column-hash
axes and ordered completed attempts. Each cell has input ID, label, Run ID,
succeeded/failed status, actual value, structured ErrorInfo diagnostics and the
actual pinned `Result.store_ref` on success. A successful None remains a success;
failed cells have errors and no saved-result ref. `cell` raises KeyError for an
unattempted coordinate. JSON schema `pynbodyext.orm.study/v1` uses ValueCodec for
values/units/typed identities and RecordRef JSON for versioned references. Strict
loading rejects duplicate/unknown/missing fields, malformed axes/cells/errors and
unpinned or mismatched typed refs. Loading never reconstructs calculators, finds a
backend, fetches values or changes Runs. `store_name` is an ownership label; pair
refs with the explicit owning backend to fetch historical payloads.

`errors="raise"` stops on execution failure. `errors="record"` continues only
RunExecutionError already recorded as failed, or a returned failed RecordedRun.
RunPersistenceError always stops: **StudyPersistenceError** holds prior completed
cells in `report`, interrupted `input_id`/`label`, and the exact original `receipt`;
its run_id/result_ref/result aliases are unchanged. The exception chains from that
receipt, which retains the original metadata cause. The interrupted cell is absent
from completed cells; no automatic attach, failure marking, retry or deletion is
performed. Other exceptions propagate. Resume is an explicit new invocation,
creating a new Run for every requested cell; reuse may retain existing pinned
payload refs, and refresh preserves older reports after database reopen. There is
no exactly-once promise, parallel executor or cross-column DAG optimization
(ADR-018).
