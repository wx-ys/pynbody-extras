# ADR-006: Typed simulation identities in result storage

Date: 2026-11-08
Status: accepted; maintainer authorized publication and merge on 2026-11-08
Work item: BUG-0009

## Context and decision

The maintainer explicitly confirmed that the project has no existing databases
or caches and needs no compatibility or migration. Adopt a new typed key format
and result-store schema. No legacy reads, dual writes or migration command.
This concerns result storage, not a replacement DAG or logical snapshot registry.

Encode identities as versioned canonical JSON with explicit tags. Support built-in
str, bool, int, finite float, None and recursive tuples. Distinguish types, including
bool/int and int/float; normalize signed floating zero. Reject mutable containers,
arbitrary objects, NumPy scalars and non-finite floats instead of stringifying or
pickling them. Providers must explicitly convert NumPy scalar IDs to built-ins;
snapshot_identity already converts halo numbers this way.

One leaf encoder in store/identity.py defines equality for RecordRef, both stores,
simulation listing and SampleTable row indexing. Preserve original identity tuples
as metadata. CalculatorSignature numerical equivalence remains unchanged. The
per-run cache stays unchanged: each run has a single simulation identity.

Bump ResultRecord to v3; reject missing/unknown record schemas on JSON load.
Existing SQL columns suffice for new databases. Snapshot/path identity, cache
refresh semantics, historical payload versions, ORM and dependencies are unchanged.

## Consequences and validation

Identities 1, "1", True and 1.0 coexist without overwriting, fetching or deleting
one another. Identical typed identities still reuse results. SampleTable must not
collapse rows through Python equality. Exercise SQLite reopen, filtered lists,
deletion, read-through, table save/load, invalid identities and deterministic keys.
Run make check and make test-all. The maintainer authorized merge after these checks.
