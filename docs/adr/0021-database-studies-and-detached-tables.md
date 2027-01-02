# ADR-021: Database studies and detached tables

Date: 2026-11-16

Status: **Accepted**.

The user approved this design for staged implementation on 2026-11-16. The additive schema, detached calculation-layer types and lazy public export are part of this decision.

## Context

ADR-020 provides single-object saving, browsing and lookup-before-load execution. ORM run_study predates that interface: it validates roots and loads before cache lookup. Mutable SampleTable and detached ORM StudyReport also have different state and serialization contracts. Merely wrapping them would not deliver a consistent, independently reopenable high-level Study.

## Decision

1. Keep the existing exact typed input × full CalculatorSignature result-store key. Study names, column labels and definition hashes do not replace it. Route both individual calls and Study cells through the Database coordinator, with the existing EvalEngine and ResultStore as owners.
2. Save Study as a frozen ordered input/signature definition. Inspect and reopen without rebuilding calculators; require code/loaders only for cells that must compute. Exact-signature live bindings are explicit and process-local.
3. Return one new detached, read-only StudyTable from high-level run and collect. Retain legacy SampleTable and ORM StudyReport contracts. Separate current-cache observations from invocation outcomes; failed/incomplete cells never claim an old or unconfirmed successful ref.
4. Give exported input and result references a persistent Database UUID namespace. Study reopens from its owning database; a portable table reopens from its own file without database, particles or project calculator code.
5. Add read-only opening and metadata-only query guarantees, including catalogue handles. Keep manual/auto/refresh and use raise/collect in the new high-level Study. Preserve old lower-level error spellings.

[Contracts, review findings R01–R12 and scenarios A01–A32](../design/database-study-2026-11-16.md)

## Layering and compatibility

Database owns Study registration, binding and coordination above ORM. Detached table/cell/reference data and portable codec validation belong to the calculation layer, with no SQLAlchemy or upward Database import. A new lazy root StudyTable export must extend the explicit import contract. Namespace and Study metadata are additive; existing result addresses and payloads are not rewritten. Read-only opening never initializes or upgrades storage.

SampleTable v1/v2 and ORM study/v1 retain their existing loaders. The new detached format has its own schema and rejects opaque/pickle tags; it does not reinterpret ambiguous legacy None cells or invent missing Run/ref history. File backup preserves database namespace but does not guarantee every pinned version is present in a diverged copy.

## Alternatives and scope

Rejected: implicit Pipeline fusion; input-cardinality-dependent Calculator.run return types; silently changing mutable SampleTable; a second execution engine. Deferred: path-only registration, shared live particle caching, not-applicable outcomes without a domain protocol, dynamic samples, cross-database/multi-input studies and distributed scheduling.

## Review and implementation

[SPIKE-0002](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/SPIKE-0002/en.md) records the design review. [FEAT-0018](https://github.com/wx-ys/pynbody-extras/blob/b06fdefa70d54fbc06ac57bb515a834eb210f6c8/docs/work/FEAT-0018/en.md) records implementation and acceptance evidence.
