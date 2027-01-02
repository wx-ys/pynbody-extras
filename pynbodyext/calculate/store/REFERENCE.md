# ResultStore contracts

[Overview](README.md) · [Maintenance](AGENTS.md) · [Shared vocabulary](../../../CONTEXT.md)

Paths in this glossary are relative to the calculate package.

## Visualization records

`ValueCodec.encode_result` is the write hook for a ResultRecord and its
retained named outputs. Ordinary encoding, hashing and signature work stay
inline. A masked array retains its data, units, mask, fill value and hard-mask
flag. Camera, View, TransferFunction, CameraPath, RenderResult and EvolutionFrame
use registered constructors. An Observation is a Measurement.

[HDF5Storage](../../viz/README.md) opts into external products above a byte
threshold. The `viz_hdf5_v1` envelope holds a checked ExternalFileRef. The
default decoder refuses to open it. Decoding a plain ExternalFileRef remains
free of I/O. Pipeline outputs can share a root item through `root_item_v1`.
Reopening a historical version requires retaining the corresponding file.

## Identity and persistence

- **`sim_signature`** — a pluggable address tuple describing *which* simulation
  object a result belongs to. Its tag says how far it can be trusted: `("sim",
  ...)` is stable across sessions, `("session", token)` is valid in this
  process only (`interfaces.is_stable_sim_identity`). Produced by
  `EvalEngine.make_sim_signature(sim)`.
- **Typed simulation key** (`store/identity.py::sim_identity_key`) — versioned
  canonical JSON used by `RecordRef`, result-store lookup/listing and
  `SampleTable` row indexing. Built-in strings, booleans, integers, finite floats,
  None and recursive tuples are supported. Types distinguish identities:
  `1`, `"1"`, `True` and `1.0` are different; floating `-0.0` and `0.0` agree.
  Providers convert NumPy scalar IDs to built-ins explicitly; mutable values,
  arbitrary objects and non-finite floats are rejected. This is independent of
  calculator-parameter numerical equivalence. See ADR-006 and
  [ADR-095](../../../docs/adr/0095-reuse-identities.md) for the identity policy.
- **`engine.make_sim_signature`** — the stable-identity seam. Default is
  a per-object lifetime token that survives address reuse. `snapshot_identity` is the stable provider
  for pynbody snapshots: `("sim", <abs path>)`, plus `("halo", <number>,
  <digest>)` or `("subset", <family name or None>, <digest>)` for a sub-snapshot.
  The digest hashes the ordered indices including duplicates. An explicit family
  can select different fields from a generic view over the same rows. Legacy
  subsets remain readable by pin. Register a fresh view for managed replay.
  Session identity applies to unverified copy-on-access snapshots, snapshots
  without a file and those with a transformation applied outside the
  calculator. `calc.run(sim)` and persistent-store runs use it by default (ADR-020);
  explicit transient stores retain their session-default behavior.
- **SimArray calibration** — array parameters and saved values include the scale
  factor `a` and Hubble parameter `h` only when their units depend on them.
  Detached values preserve these factors for `in_units`, slicing and copying.
  Convert to physical units before arithmetic that returns ordinary SimArrays.
  Legacy values missing calibration can be inspected with a warning. Recreate
  ambiguous parameters from the original calibration before re-executing.
- **`LogicalSnapshotIdentity`** (`runtime/logical_identity.py`) — explicit
  project/simulation/timestep string IDs, optional data `revision` (default None),
  and user-managed `loader_id` (default "default"). None revision means data edits
  do not change the key; users refresh affected computations with `reuse=False`.
  A supplied revision or changed loader ID creates a separate cache identity.
  This data revision is distinct from `RecordRef.version_id`, which identifies
  a result save. Labels assert equivalence; they do not prove file contents equal.
- **`ConfiguredSnapshotIdentity`** — callable `sim_identity` provider mapping
  explicit local paths/prefixes to logical identities. Paths are normalized at
  configuration time and are not part of configured cache keys. Aliases may share
  an identity; conflicting normalized locations raise ValueError. The copied
  configuration has versioned JSON round-trip with absolute locations. Unknown
  snapshots retain `snapshot_identity` fallback, and externally transformed roots
  or views stay session-only. No file scanning, fingerprints, automatic loading or
  global registry. See ADR-008; revision is optional by explicit user choice.
- **Read-through store** — `calc.run(sim, store=store)` returns the stored
  result when the key is present (`result.from_store`), and computes and stores
  it otherwise; `reuse=False` recomputes, saves a new version and updates the
  current cache. `result.store_ref` identifies the saved/reused version, or is None
  when persistence did not occur. A persistent store is
  neither read nor written when either half of the key is session-only.
  In-place array edits are not part of the key.
- **Content-addressed key** — the composite store identity:
  `(sim_signature, calculator_signature.hash)`, the full 64-character hash. Two
  identical computations derive the same key; a changed calculator or object
  derives a different one. Numbers compare by value (`CalculatorSignature.identity()`:
  `30` and `30.0` share a key). A hit is checked against the requested payload
  (`SignatureMismatchError`), and a persistent store refuses an unstable
  signature (`UnstableSignatureError`). `short_hash()` is for display only.
- **`ResultStore`** (`store/base.py`) — the persistence seam. `store`/`fetch`/
  `get`/`has`/`delete`/`list_refs`/`list_versions` over six abstract primitives
  (`_put`, `_get_by_key`, `_delete`, `_list`, `_get_version`, `_list_versions`).
  Every save atomically appends a version and updates the current cache.
  `ResultRecord.validate_write` checks the address before database registration
  or encoding and returns a write copy and the executed recipe without saving anything.
  It captures the execution metadata, top-level dictionary and named output slots.
  Keep the source stable during capture. Large arrays and nested payloads are
  shared, so avoid changing them in place until the save finishes.
  Manual saves and `ResultRecord.from_result` require an OK root, no collected
  errors and execution provenance. The supplied calculator must match the
  executed recipe, including its full hash and original runtime key. The root
  node and any captured live input must agree with the provenance. Equivalent
  numeric parameters retain the executed representation. The typed input
  must match, except that the caller may assign a stable address to a session
  input. The record retains the original identity alongside the alias. An
  existing receipt fixes the address for subsequent saves of that result.
  A fetched result retains the original execution input and source pin.
  Re-saving may advance the version at that address. Substituting another
  address, an unpinned reference or edited input provenance is rejected.
  Conflicting or incomplete provenance raises `ValueError` before encoding.
  A successful `None` is valid, including in a retained named output.
  This check does not revalidate the numerical payload, audit old versions or
  change historical reads.
- **`RecordRef`** — a typed simulation + full calculator hash address, optionally
  pinned by `version_id`. `cache_key` identifies the computation; `key` also
  includes its version when pinned. `store()` and `Result.store_ref` return pinned
  references, whose `fetch` remains unchanged by refresh or cache invalidation.
  `get`/`has`/`load` and unpinned refs use the current cache; `list_refs()` lists
  current unpinned addresses; `list_versions(ref)` lists saved versions in insertion
  order. `delete` only invalidates current cache (a pinned ref must still be current),
  retaining all historical versions without promoting an older one. Reference JSON
  preserves identity types and version, and must be paired with its owning backend.
  No automatic historical GC or legacy migration; see ADR-007.
- **`SignatureCatalog`** (`store/catalog.py`) — keys (full signature hashes)
  mapped to their signatures and optional labels: turns a key back into the
  calculator (`catalog.calculator(key)`) and its expression. Looked up by full
  key, unique prefix of >= 8 characters, or label; a label names one key.
  Saved as JSON; `ResultStore.catalog()` collects the calculators a store holds.
- **Record** (`store/base.py::ResultRecord`) — one self-describing, codec-encoded
  row (value + named + provenance), serializable via `to_json`/`from_json`.
  The current schema is `pynbodyext.result.store/v4`; JSON loading refuses missing
  or unsupported schema versions and missing/empty `version_id`.
- **`ValueCodec`** (`store/codec.py`) — portable value serialization (numpy,
  pynbody `SimArray` with units, scalars, nested structures, pickle fallback).
  Object arrays retain shape, C-order element boundaries and units via a
  versioned tag. Structured arrays use NPY with pickle disabled; object fields,
  nested dtype metadata and unreadable/non-lossless dtype headers are rejected
  before saving. NPY headers have a 1 MiB limit on read and write, independent
  of the size of the array data. Ordinary numerical-array tags remain unchanged. Legacy object
  tags remain readable with their original shape limitations.
- **`ExternalFileRef`** (`store/external.py`, exported by `calculate.store`)
  — frozen descriptor of a caller-owned absolute local path or file URI (empty or
  localhost authority), nonempty `media_type`, nullable nonnegative integer
  `size_bytes` and lowercase 64-hex `sha256`. Strict descriptor JSON uses
  `pynbodyext.result.external-file-ref/v1`; ValueCodec uses `external_file_ref_v1`.
  Construction/JSON/codec operations never access the file, and ordinary strings
  remain strings. Explicit `inspect(verify_checksum=False)` returns a frozen
  `ExternalFileInspection(status, reason, checksum_verified)`; statuses are
  available/missing/changed, access errors propagate, and SHA256 reads occur only
  when requested with a supplied digest. Available without a verified checksum
  does not establish content equality or readability. ResultStore versions pin
  descriptors only: fetching an old version cannot restore overwritten external
  bytes. Callers maintain distinct/versioned paths for reproducible history; no
  automatic copy/delete/externalization is provided. See ADR-013.
- **tangos** — the Python package this store is modeled on; a relational DB that
  interns name strings. We deliberately diverge.

## Persistence entry points

The store seam is reachable from the live execution paths:

```python
engine = EvalEngine(sim_identity=lambda sim: ("sim", "snapshot_103", "halo_0"))
engine.run(calc, sim, store=store)                    # direct engine
calc.run(sim, store=store, sim_identity=path_identity)  # calculator-level
calc(sim, store=store, sim_identity=path_identity)    # __call__ alias
```

The result is persisted automatically on a clean run keyed by
`(sim_identity(sim), root CalculatorSignature.hash)`. `store` and
`sim_identity` are both optional, so existing callers are unaffected.

To give a snapshot a location-independent identity, pass an explicit provider:

```python
from pynbodyext.calculate import ConfiguredSnapshotIdentity, LogicalSnapshotIdentity

logical = LogicalSnapshotIdentity("my-project", "simulation-A", "099")
identity = ConfiguredSnapshotIdentity({
    "/data/old/snapshot_099": logical,
    "/data/new/snapshot_099": logical,
})
result = calc.run(sim, store=store, sim_identity=identity)
# After changing data, explicitly refresh each affected calculation/subset:
refreshed = calc.run(sim, store=store, sim_identity=identity, reuse=False)
```

For separate data versions use `revision="r2"`; for interpretation changes use a
new `loader_id`. Construct a new provider when changing bindings or IDs. Without
revision there is no automatic invalidation of other cached computations/subsets.
The provider serializes with `to_json()` / `from_json()`; paths are local location
configuration, so moving to another machine requires rebinding its locations.
These APIs also work with `EvalEngine(sim_identity=identity)` and
`SampleTable(..., sim_identity=identity)`.

Loading back is the mirror image — `store.load(sim_signature=...,
calculator_signature_text=...)` deserializes the stored signature text into a
runnable calculator and returns a `Result` with `.calculator` attached (or
`None` on a miss):

```python
result = store.load(
    sim_signature=("sim", "snapshot_103", "halo_0"),
    calculator_signature_text=record.calculator_signature_text,
)
if result is not None:
    rerun = result.calculator.run(sim)   # the recipe is rebuilt from the text
```

A saved reference can be serialized and fetched after recomputation or reopening
its database. Keep the backend location alongside it:

```python
from pynbodyext.calculate.store import RecordRef

first = calc.run(sim, store=store, sim_identity=path_identity)
saved_reference = first.store_ref.to_json()
refreshed = calc.run(sim, store=store, sim_identity=path_identity, reuse=False)
original = store.fetch(RecordRef.from_json(saved_reference))  # first saved result
assert original.store_ref == first.store_ref
assert refreshed.store_ref != first.store_ref
```

## Publication and replay

The in-memory adapter protects the version, history and current pointer together. A standalone SQL store uses a transaction for publication even with a caller-owned SQLAlchemy autocommit engine. It restores the connection's isolation policy on pool return. An explicitly forced SQLite driver mode that prevents rollback is rejected. Do not reenter a shared in-memory SQLite connection during store access.

A live calculator attached on read must match the recorded signature. Stored node IDs are local to a version. Use the output name for a known measurement and a pinned `RecordRef` for a specific saved version. See [ADR-097](../../../docs/adr/0097-execution-and-replay.md).
