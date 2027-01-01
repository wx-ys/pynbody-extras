## 2027-01-01 — Stage 3

- Start at 3d149027 after PR #191. Reproduce the graph, identity, discovery and transaction cases from L14 and L15.6–8 in a single isolated branch. Use independent arithmetic, registry and storage controls before changing the respective owners.
- Keep scientific inputs, historical read access and publication receipts from BUG-0030 through BUG-0032. Do not infer replayability from successful historical reads.

## 2027-01-01 — Execution

- The merged baseline accepted a declared cycle. Summing 64 single-row views produced 1856 and 513 in two runs instead of 2080. A full-cache writer left a stale total of 6 after increasing the mass to 9. A mutating postprocessor changed an earlier column. Nested partial results suppressed a successful retry.
- Validate the dependency path, preserve explicit records, limit alias lookup to unambiguous names and keep the top-level output keys. Tie temporary views to the existing session identity and copy the filter buffer. Declared writes invalidate previous reads and bypass parent hits. Verify signed fields before automatic publication.
- All 11 execution controls passed, including Boolean operand evidence under a scoped filter. The tests use synthetic particles. Next verify portable methods, discovery failure and publication.
