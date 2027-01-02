# Calculator contracts

[Overview](README.md) · [Maintenance](AGENTS.md) · [Shared vocabulary](../../CONTEXT.md)

See [FEAT-0044](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0044/en.md) for typed bin queries, value operations and the migration from particle properties. The [bin guide](bins/README.md) includes examples for plugin authors. The [property inventory](bins/MIGRATION.md) maps the public exports to bin queries, postprocessors and specialized measurements.

## Glossary

Use these terms exactly. Don't drift to synonyms.

- **Calculator DAG** — the composed execution graph (`CalculatorBase` +
  mixins, `PropertyBase`, `PostprocessorBase`, `FilterBase`, `TransformBase`, `Pipeline`). Each node
  produces a `ResultNode`; the graph is resolved and executed by `EvalEngine`.
- **Pipeline transform scope** — standalone measurements and individual
  outputs restore default transforms after their values are materialized.
  A transform bound to the enclosing `Pipeline` spans all its named outputs.
  Each output restores its own
  reversible transforms before its sibling runs. On exit the Pipeline restores
  its caller's frame, including a native transform handle already active on
  entry. Borrowed numerical arrays retain their measured values and units.
  Detaching a masked SimArray preserves its mask, fill policy and the a and h
  factors used by its unit. Branch and measurement scope revision 2 separates
  these calculations from earlier copies that could lose the calibration.
  After reversion a Bin retains measured columns. A new particle read requires
  the original binning frame. Use `select` or `with_active` before reversion.
  [ADR-081](../../docs/adr/0081-composable-grid-measurements.md) restricts
  per-bin dependencies to reversible calculations. Elsewhere an explicit `NEVER` retains
  the requested mutation. Failure to restore a required transform stops further
  outputs, including with `collect_partial`. [ADR-022](../../docs/adr/0022-pipeline-transform-scopes.md)
- **`PostprocessorBase`** (`nodes/postprocessors.py`) — a value-consuming property
  role exported by `pynbodyext.calculate`. Decorated scientific subclasses
  implement `process(value)`; the adapter owns `calculate(sim, params)` and
  delivers `params.source` unchanged, including units. Its required keyword-only
  `source` is one Calculator dependency declared through `Param`; raw `Result`,
  `RecordRef`, and extra dynamic parameters are rejected. Other dataclass fields
  are static configuration read through `self`. The existing Calculator DAG,
  property/runtime lifecycle, signatures, and result-store receipts remain the
  owning seams; there is no second executor or signature node kind. See ADR-014.
  [ADR-093](../../docs/adr/0093-measurement-frames.md) extends measurement
  scopes to ordinary operands and postprocessor sources. The engine restores
  each default transform after materialization, including on failure or
  interruption. Progress errors cannot cancel restoration. The original
  measurement failure takes precedence. A successful standalone Transform
  transfers its handle to the caller. Use `revert=False` to retain a bound
  mutation. Affected recipes use a new identity for automatic reuse.
  Existing pinned versions keep their original measurements.
- **`CalculatorSignature`** (`result/signature.py`) — a frozen, structured
  description of a calculator (class + `deps` + parameters), with a content
  hash (sha256 of schema + payload) and a JSON text. *Not* a display name.
  Two independent flags: **constructible** (the payload can rebuild the
  calculator) and **stable** (the hash is the same in every session, so it can
  key data that outlives the process). Opaque nodes and `LambdaProperty` callables
  receive process-local tokens that stay unique after the objects are collected.
  A standard `Pipeline` fixes its ordered output names and children at construction. Its
  transform-scope version contributes to the hash of any containing recipe,
  including recipes using Pipeline subclasses. Historical receipts retain
  their original keys. A node's `name` is a label.
- **Signature name** — how a payload names a calculator class: the class's own
  `signature_name` (conventionally its public import path, e.g.
  `pynbodyext.filters.Sphere`), else its class path. Not inherited: a subclass
  is another calculator. Registered at class creation
  (`interfaces.register_signature_type`), unique, and resolved back by
  `interfaces.resolve_signature_type`. A retired name cannot restore a renamed calculator.
- **Signature version** — a class's own `signature_version` (default 0, omitted
  from the payload). Bump it when what the calculator computes changes for the
  same parameters: the key changes, so stale stored results stop matching.
- **`from_signature_payload`** — optional classmethod, the inverse of
  `signature_payload()`; it makes a hand-written (non-dataclass) node
  rebuildable from its signature.
- **`SampleTable`** (`sample.py`, the `sample` layer above `bins`) — objects
  (rows, keyed by simulation identity) × calculators (columns, keyed by
  signature), so each cell is a result-store key and a study computes only what
  the store lacks. `compute` / `add` / `fill_from_store` / `from_store`;
  `column`, `where`, `missing`; `to_dataframe` (column metadata in
  `df.attrs["pynbodyext"]`), lossless `save` / `load` (JSON, values via
  `ValueCodec`, columns via the catalog). Cells are separate runs: shared
  dependencies are not shared between columns. Default labels for configured
  logical snapshots include their logical fields plus any halo/subset suffix;
  callers can still supply an explicit row name. `SampleRow.refs` holds each
  successful cell's actual pinned `Result.store_ref`; retries clear stale refs
  on failure or success without persistence. Optional `store_name` labels the
  owning backend; filtering and exports retain it without automatically locating
  or querying a backend. JSON schema `pynbodyext.sample.table/v2` preserves and
  validates pinned refs against typed row identity and column signature. Loading
  requires the current schema. DataFrame metadata keys identities and refs
  by `sim_identity_key`, with ordered `identity_keys` alongside possibly duplicate
  display names. Name-only lookup requires one matching row. Supplied names and
  objects must have equal counts before computation. Numeric columns retain
  complex values and use NaN for missing cells. Loading restores values and references.
  Call `store.fetch(row.refs[label])` to read a historical version. See ADR-011.

  `missing()` and `fill_from_store()` cover labels absent from `row.values` and
  null cells with a matching `row.errors` entry. `row.get(label, default)` returns
  the default for these cells. A successful `None` is a measured value, even
  without a store. Preserve any existing null without a recorded failure,
  including historical entries whose origin is unknown. A failed run clears
  the previous value and receipt and records the diagnostic before applying
  `errors="raise"` or `errors="record"`. This includes errors collected by a
  calculator. Use `add(obj, reuse=False)` to recompute a row explicitly.
- **Repr style** — how a calculator object renders in a notebook, set by
  `display.set_repr_style` (session-wide) or `display.repr_style` (a `with`
  block): `rich` (cards, `<details>`, badges, inlined CSS) or `simple`
  (GitHub-sanitizer-safe: `<h4>`/`<h5>`/`<p>`/`<table>`/`<pre>`/`<code>`/
  `<strong>`/`<br>` only, no attributes — so a notebook pushed to GitHub renders
  cleanly).
  *Not* a data property: every style shows the same fields, only the markup
  differs.
- **`Card`** (`display.py`) — the style-neutral description of what an object
  shows: a title, optional badges, `label -> value` rows and blocks (`Fields`, `Table`, `Metrics`,
  `Pre`, `Section`). Values are fragments (plain values, `Code`, `Badge`), never
  pre-rendered HTML. Objects build a card in `_repr_card()`; one renderer per repr
  style turns it into markup (`register_repr_style` adds a dialect). Notebook objects
  honor MIME filters. Requesting only `text/plain` skips all HTML report builders.
  `repr_style(..., details="auto")` uses a summary for large graphs. A calculator
  gets a budget of 64 estimated node occurrences and 16 levels. Reused inputs
  count at each use. Generic wrappers can encode children in both payload and
  dependencies. Results defer reports above 64 nodes, edges, named values,
  warnings, errors or cache events, 256 phases or 8192 stored cache characters.
  These are presentation heuristics. The summary skips signature construction
  and lists report attributes in `Card.deferred_attrs`. Accessing an attribute
  builds that report independently. `details="summary"` always uses this path,
  while `details="full"` restores the complete card with embedded rich sections.
  The mode is context-local and inherited by nested style blocks. Python
  `repr(calc)` keeps its original meaning for recipe key ordering.
- **`InfoView`** (`display.py`) — mixin for a value object that renders itself.
  The subclass defines `_display_rows()` once; the mixin derives the compact
  `__repr__` and the per-style HTML. Adopted by `ProvenanceInfo`, `PerfSummary`,
  `ValueSummary`, `ErrorInfo`, `PhaseRecord`, `AccessObservation` and the result
  dict views.
- **`TextReport`** (`display.py`) — a `str` subclass returned by the view
  attributes (`Result.execution_tree` / `.performance` / `.cache`,
  `CalculatorBase.dependency_tree`, the `Result.report_*()` builders). It behaves
  like `str` everywhere but also renders as HTML, so one name serves both the
  text and the notebook view.
- **Section attribute** — the rule tying the two display layers together: a
  *drill-down* section (`Section(attr=...)`) is reachable as an attribute whose
  name is the section title in snake_case (``Execution tree`` ->
  ``.execution_tree``). The `simple` card does not inline drill-downs; it lists
  exactly those names under *Details*, so a reader drills down by typing an
  attribute, never by calling a method. A section without an `attr` is inlined in
  every style, so nothing is hidden without a way to reach it. Card sections
  render from the attribute's own rows, so the two cannot drift.
- **View-only attribute** — a public attribute that exists only to render
  something already reachable elsewhere. Deliberately avoided: the detail lives
  on the object itself (via `InfoView`) or on the report method (via
  `TextReport`).

## Selection observations (ADR-023)

An addressable particle calculation can return `Result.selection_observations`.
A Selection origin freezes the consumed Filter, resolved parameters, parent,
ordered root indices and frame at selection. A Selection use connects that
origin to an output path, dependency occurrence and role. An output observation
records its measurement frame, including for unfiltered leaves. A complete
SelectionContext describes the root revision, particle targets, units and ordered
observed operations. Pure calculations can operate without a persistent root.
The value-only batch path omits collection. [ADR-023](../../docs/adr/0023-selection-observations.md)

## Replay and measured bin grids (ADR-025)

- A calculator's `signature_key` is a versioned spelling of its canonical
  signature. The full hash remains the only calculator part of a store key.
  `nodes/recipes.py` owns registered-type validation for replay, jobs and
  Study preflight. Metadata queries expand a key without constructing nodes.
- Ordered eager queries belong to the grid recipe. Live bin caches are local
  to the parent selection path. A saved grid is a snapshot of materialized
  fields, including dependencies, at one pinned version.
- [BUG-0022](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/BUG-0022/en.md) records `bin_query_version=1`
  for nonempty `active` queries. Recreate eager recipes from their constructors
  to calculate under the new key. Old keys still address historical values.
  A bare grid retains its key. To replace previously saved lazy measurements,
  rerun on the particles without reuse, request the fields and save a new version.
- [FEAT-0065](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/FEAT-0065/en.md) uses `bin_query_version=2` for
  eager distributions and potentially dependent measurements. Grids materializing
  only counts, unweighted sums and density columns keep version 1.
  Recompute old ambiguous duplicate field labels on the particles before reuse.
  See [weighted queries](bins/README.md#compare-weighted-distributions).
- [ADR-081](../../docs/adr/0081-composable-grid-measurements.md) uses
  `bin_query_version=3` for transformed coordinate dependencies and transformed
  per-bin calculators. A named selection keeps the original query or calculator
  digest. The column projection records units and the empty-cell policy.
  Rebuild affected radial, free-fall, equilibrium and CGM recipes when remeasuring.
- `bins/archive.py` owns the shared grid and the field inventory.
  `ValueCodec` owns the array representation. A `SavedBins` cannot load
  particles or compute missing data. `Database.describe(ref)` reads the
  stored summary only. No summary becomes a cache key.

## Reuse and recovery of a measurement

Calling `.keep()`, `.named()` or `.record()` requests a fresh execution record. So does `default_record_policy=RecordPolicy.FULL`. A result store, database auto mode and live Study columns honor these requests even when a saved total is available. Ordinary reads can still reuse that measurement. The previous version remains accessible by its pinned reference.

The engine checks for cycles in declared dependencies. Shared children are valid. Explicit record requests survive arithmetic and tuple composition. Read repeated local output names through the nested dictionaries in `result.value`. Only unambiguous names have a global shortcut, with top-level outputs taking priority.

For declared writes, `CachePolicy.FULL` cannot skip the operation. A mutating postprocessor takes a private copy of its input, so budget for that copy. A failed extension may already have changed the snapshot. The engine invalidates earlier reads. Only managed transforms have automatic restoration.

Arithmetic constants preserve the difference between integer and floating input. For example, `m ** 2` and `m ** 2.0` can select different NumPy operations. Integer arithmetic can still overflow. Comparisons preserve operand order because a unit conversion can round in one direction. Supply mapping entries in the desired order. For a portable grid measurement, supply the bin recipe or the complete saved product. A live field alone is local to the session.

A missing historical method marker warns on ordinary reconstruction. Unsupported method versions stop reconstruction. Strict keys require the current identity. When a previous implementation is unavailable, read its pinned value or explicitly create a new measurement. See [ADR-097](../../docs/adr/0097-execution-and-replay.md).
