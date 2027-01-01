# Database contracts

[Save contract in Chinese](REFERENCE.zh-CN.md) · [Overview](README.md) · [Maintenance](AGENTS.md) · [Shared vocabulary](../../CONTEXT.md)

## Database interface (ADR-020)

`pynbodyext.Database(path)` is the lazy, optional SQLAlchemy entry point above ORM.
The user interface is `cc.run(sim)`, `res.save(db, name=...)`,
`db.snapshots[key].results[cc | alias]`, and database-object `.load()`.
`manual` computes only, `auto` reuses or computes/saves, and `refresh` always
computes a new immutable version. No database means manual; explicit Database or
its object handles default to auto. `db.use()` uses a ContextVar, restores outer
state on exit, and never holds a write transaction across particle IO/execution.
Explicit legacy store/reuse calls bypass ambient Database settings; mixing old
and new explicit policies fails before execution. Cross-database object ownership
is checked, while explicit result copies preserve the captured input identity.

High-level `.run()` now captures immutable SavedInput facts and CalculatorSignature
before execution, with snapshot_identity as its default for file-backed inputs.
Direct EvalEngine defaults remain session-only. Capture retains root-relative
indices and physical unit basis, not a strong sim reference. Known partial file
loads require a logical identity with a custom loader; default persistence refuses
to identify them as complete files. In-place particle edits still require refresh
or a new revision. No content fingerprint or particle archive is introduced.

Database opts into `AnalysisRepository(..., allow_path_inputs=True)`. Path inputs
have no invented Simulation/Timestep; direct repositories remain logical-only by
default. Typed identities, ResultStore, ValueCodec and EvalEngine retain ownership.
`database` is above ORM; calculate uses dependency-free interfaces. The package root
exports `Database` and `StudyTable` lazily (ADR-020 and ADR-021).

InputInfo captures reload facts, aliases bind full calculator hashes per input,
and SaveOperation records exact receipts before payload writes for explicit
`db.recover(ref, operation_id=error.operation_id)`. A receipt alone selects
the producer. A cache hit has its own managed Run and needs its own operation ID.
Ordinary shared readers exclude pending producers. A pinned inspection carries
`publication_pending` and cannot be published again until recovered and refetched.
Confirmed local copies inherit staged member and frame observations only when
their encoded measurement and provenance match the original. Keep the original
pin independently of the last destination. A metadata-only `bind_alias` follows
the recipe's current pointer. Check names under the same writer that records
the receipt. Until confirmation a conflicting recipe cannot claim that name
through another save or a direct binding. If payload durability is unknown,
inspect the receipt before retrying. A pre-receipt failure has no name claim.
Manual saves apply the [result write checks](../calculate/store/REFERENCE.md#identity-and-persistence)
before registering an input, recipe, alias or member observation. A rejected
execution or conflicting address leaves no new staged metadata. The database
requires a file-backed stable input even for a successful calculation. Registration,
member staging and encoding use the captured result. The caller receives the receipt.
Auto/refresh calls have Runs, including cache hits and loader
failures. Deferred manual save does not fabricate an earlier Run. Immutable
ResultSummary rows support bounded listings joined to current store metadata;
legacy writes with no summary remain visible as summary-unavailable, without
reading their payload. Independent metadata/payload transactions retain explicit
recovery, not a distributed-transaction guarantee.

Catalogues use scientific namespaces and original typed IDs. The qualified
HaloNumberCatalogue adapter copies its integer membership vector and uses the
shared particle_index_digest, so first execution loads particles once and hits
load none. Unknown adapters leave exact saved views in selections with a notice.
Registered subhalos can browse/load explicitly linked selections; the number-array
adapter does not infer their host relationships. Halo Selection descriptors add
an exact view-identity discriminator; existing subset descriptors are unchanged.
Reload and recovery validate root/count/indices/digest and the owning Selection.

User documentation: [English](../../docs/database.md), [中文](../../docs/database.zh-CN.md),
[executable real-file example](../../examples/save_results.py).

## Database studies (ADR-021)

A **Study** freezes exact registered **ObjectRef** rows and ordered labels with
full CalculatorSignature values. Its digest identifies the definition and a
saved name binds immutably to that digest. Explicit live bindings are
process-local and must still match before work starts. Study storage is additive
and shares a persistent Database UUID with exported references.

A **StudyTable** is a detached invocation or cache observation. It retains
the source definition, explicit cell states, protected values and pinned
**SavedResultRef** receipts scoped to the source UUID. Collect pins all selected
versions in a local read snapshot. Run and individual calls share Database
coordination with the existing ResultStore key and EvalEngine. Failed or
incomplete cells never carry a successful ref. A separate recovery receipt can
identify a save to finish explicitly. Exact selectors identify individual
coordinates in the same definition. The table's portable schema carries no
calculator instances and admits no opaque ValueCodec payloads.

Read-only opening skips initialization and uses a read-only SQLite file or
read-only PostgreSQL transactions. Metadata browsing and planning load no particle data. Manual
Study computation creates no Run or stored value. Legacy SampleTable and
ORM StudyReport keep their own contracts and schemas.

### Study timelines and batches (ADR-027)

`StoredTree.study` freezes the recorded main branch. An optional timeline in the
v2 definition associates its available points in order with exact subhalo rows.
Missing catalogues, missing subhalos and unknown particle membership are axis
annotations. They never enter the cache grid. `StudyTable.timeline` projects
the existing cells with their units, masks, errors and pinned refs. Ordinary
v1 definitions retain their prior digest and schema.

`StudyTable.align_redshift` compares two detached timelines using explicit
snapshot redshifts. Nearest neighbours may repeat. An out-of-tolerance pair
keeps the candidate coordinates and masks the right measurement. The source
definitions, recorded gaps and pinned references remain unchanged.

`Database.study_batches` consumes ordered rows one page at a time. Each batch
is an independent Study with the same frozen columns. An optional particle
budget counts the registered indices or root length, with a single oversized
object on its own. Identity checks apply within a batch. Preflight may share
verified metadata per call.

### Scoped particle reuse (ADR-028)

By default each particle request loads independently. A serial
`with db.particle_cache()` retains one validated raw root across requests and
batches. Each consumer gets independent copy-on-access arrays with the original
root identity and particle order. A transformed selection frame retains its
synthetic identity. Result hits never request particles. See
[ADR-028](../../docs/adr/0028-particle-cache.md).

## Database members and output discovery (ADR-024)

`Input.members[selector]` browses registered exact particle sets. Multiple
origins can point to one set. `Member.origin` selects its unique source,
`Member.used_by` identifies actual uses in saved versions, and
`Member.load(frame="selection")` replays a supported witnessed frame.
`db.results.where(...)` returns hits for individual named outputs and
database-qualified pinned receipts. Catalogue inventories and result hits share
`object_locator` and `host_locator` for joins across scientific objects.
[ADR-024](../../docs/adr/0024-saved-members-and-output-discovery.md)

## Exact particle overlap and SubLink topology (ADR-026)

- `Input.overlap` compares distinct root indices within a single database
  and snapshot revision. Order and multiplicity enter only `same_sequence`.
  Catalogue host links, particle overlap and temporal ancestry are independent.
- `_sublink_io.py` reads topology columns. `sublink.py` validates
  and traverses them without SQLAlchemy. SubhaloID is a pointer target.
  (SnapNum, SubfindID) identifies a catalogue object within a tree version.
  The first-progenitor link alone defines the main branch.
- `database/trees.py` persists an immutable (project, name, revision) and its
  optional per-snapshot catalogue bindings. Tree traversal requires no particles.
  A missing target in a cutout raises KeyError when followed. A terminal
  pointer is -1. Keep external links out of foreign-key constraints.

## Timeline access and interrupted registration

`table.timeline.cells_for_label(label)` projects a fresh ordered mapping of
`(SnapNum, SubfindID)` to detached cells in one pass. Each entry has the same
status, reason, value availability and receipt as `cell(key, label)`. Unknown labels
raise `KeyError`. A skipped catalogue node remains on the axis. A row removed
by a table filter has reason `filtered_out`. Neither creates a cache entry.
See [branch checks](../../tests/test_branch_study.py).

Catalogue registration commits one object at a time. If the fourth write fails,
the first three stay visible. Retry the ordered input to reuse the same keys.
Read the catalogue and exact typed object in the same write transaction.
See [registration checks](../../tests/test_database.py).
