# ADR-097 · Execution and replay boundaries

[简体中文](0097-execution-and-replay.zh-CN.md) · BUG-0033 · 2027-01-01

## Decision

The maintainer accepted the execution and replay direction in PR #192 and delegated the review fixes and merge. The same eligibility check applies to direct runs, database auto mode and live Study columns. A full default recording policy needs fresh execution. Study planning checks the live request per label, even when two labels have the same measurement key. Historical reads continue to use pinned values.

Commit query shortcuts with the provider tables. An interrupted commit restores the prior class attributes. Standalone SQLite adapters sharing a StaticPool serialize checkouts across threads. Callers still own direct access to the underlying engine.

A calculator describes a measurement. The engine owns evaluation and reuse. A recipe hash can identify a scientific request without identifying its live view, effects or record requirements. Keep graph validation linear in declared nodes and edges before signing their state. Distinguish the active path from completed children. Preserve retained intermediate operations and bypass parent hits that would drop explicit child records. A short label is usable only when unambiguous. Refer to nested values through the output mappings.

Borrow the root snapshot. Use a lifetime-safe identity for temporary views and own a selection mask at the filter boundary. Treat a declared write as an invalidation even when the writer fails. A mutating postprocessor receives a private copy. Revalidate before publication. Reversible transforms keep their existing restoration contract.

An operation key must describe the exact operation, ordered operands and relevant numeric types. Reject uninterpretable methods and report legacy differences. Keep immutable historical records available without requiring new execution. An interrupted provider family must fail closed without committing a subset. A standalone store must publish a version and move its pointer together or leave the prior state available.

These changes concern graph and store contracts. They do not certify integer arithmetic against overflow, infer missing historical data, or change the input identity schema.
