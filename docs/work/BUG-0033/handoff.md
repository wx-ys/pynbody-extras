## 2027-01-01 — Stage 3

- Start at 3d149027 after PR #191. Reproduce the graph, identity, discovery and transaction cases from L14 and L15.6–8 in a single isolated branch. Use independent arithmetic, registry and storage controls before changing the respective owners.
- Keep scientific inputs, historical read access and publication receipts from BUG-0030 through BUG-0032. Do not infer replayability from successful historical reads.

## 2027-01-01 — Execution

- The merged baseline accepted a declared cycle. Summing 64 single-row views produced 1856 and 513 in two runs instead of 2080. A full-cache writer left a stale total of 6 after increasing the mass to 9. A mutating postprocessor changed an earlier column. Nested partial results suppressed a successful retry.
- Validate the dependency path, preserve explicit records, limit alias lookup to unambiguous names and keep the top-level output keys. Tie temporary views to the existing session identity and copy the filter buffer. Declared writes invalidate previous reads and bypass parent hits. Verify signed fields before automatic publication.
- All 11 execution controls passed, including Boolean operand evidence under a scoped filter. The tests use synthetic particles. Next verify portable methods, discovery failure and publication.

## 2027-01-01 — Recipe and discovery

- Integer and floating exponents had the same portable key. Exact equality also reordered operands, and print settings affected extended precision. A subclass could replay as an ordinary operation. Grid columns with different edges collided. Versionless method payloads changed silently. An interrupted provider scan could report a partial catalogue as ready.
- Typed arithmetic constants and ordered comparisons now preserve execution semantics. Ordinary physical radii still share equivalent requests. Opaque grid columns retain a session identity. Special operations require the exact implementation or the general reconstruction protocol. Unknown methods stop replay and missing historical method markers warn on ordinary reconstruction.
- Two parser-count tests previously used interchangeable arithmetic constants. Kept the parse-count and original integer spelling checks on matching physical radii. The first interrupted-type probe hit a host ownership check before the intended failure. Changed the probe to exercise registration directly and verified the rollback in a clean interpreter. The other 279 integration cases passed. Next exercise store transactions and the complete branch.
