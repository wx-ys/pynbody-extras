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

## 2027-01-01 — Publication and replay integrity

- The in-memory adapter could leave a new version in history after an interruption. SQLite autocommit exposed a version before the current pointer changed, and a nested checkout could roll back a writer. The stored node name `stored:2` also returned 6 via node lookup and 3 via output lookup. Fix the two visibility boundaries, isolate stored IDs by version and check the attached live recipe.
- Reject duplicate JSON or decoded mapping keys, duplicate outputs, unknown ordered mapping markers, conflicting catalog prefixes and mismatched SQL columns. The private-import check found three additional uses of a private JSON helper. Export it from the utilities package and use the same entry point for all six consumers.
- Initial suite failures included field documentation, a stale disclosure catalog, a test assuming integer and floating arithmetic were equivalent, and three pinned photometry and visualization digests. Keep the equivalent physical-radius control and reject rebinding an executed integer calculation to floating arithmetic. Name-bound operation settings and camera records retain their original encodings. User mappings, including a custom postprocessor's nested measurement, retain order. All three original digests passed without changing their expected values.
- The 229 focused cases passed. Two provider subprocesses subsequently read a partially edited import graph. The 56 isolated provider, import and replay controls passed after the edit. Repeat the complete test set with sources held fixed.

## 2027-01-01 — Stored measurements and explicit records

- With a fixed import graph the whole suite passed 10,824 cases. The 11 optional pandas skips passed in a separate 101-test run. A further control found that a cached total of 12 or 20 could suppress a later request for the contributing mass. Reproduced in both a standalone store and database auto mode.
- Let the checked graph distinguish fresh execution requests from ordinary reads. Explicit node names, record policies and declared writes bypass a saved total. Existing pinned versions and the ordinary cache address remain available. Both new controls failed before the change and passed after it.

## 2027-01-01 — Integration and review

- After the final record checks, 314 focused cases passed. The complete locked Windows Python 3.11.15 run with a rebuilt native module covered all 596 test modules in four disjoint groups. Results were 2,323, 2,982, 2,153 and 3,368 passes, totaling 10,826 with 11 optional pandas skips. All 101 cases in the six affected modules passed with pandas 3.1.2 available.
- Distribution versions, lock, Ruff, both mypy checks, the private-import comparison, documentation validation, disclosure regeneration and its 410-tool audit passed. Keep unrelated retention work out of this branch by exercising expiration against a temporary local clone.
- No external PostgreSQL instance was used. The PostgreSQL 17 job is part of the separate P3 workflow. Independently review ADR-097, especially fresh record requests, interruption handling and the session boundary of detached grid fields. No migration of pinned measurements is required.

## 2027-01-01 — PR #192 review

- Reproduced an overlapping StaticPool checkout during a pending write, a leaked factory namespace after interrupted publication and reuse of incomplete records in direct, database and Study execution. Both Study columns were planned for reuse even when only one could reuse a total. A full default policy now forces execution, including on a bound Study column. Ordinary reads and detached historical reads retain their contracts.
- Serialize checkout through pool return for sibling StaticPool adapters. Protect shortcut installation and table commit together. The numeric-type report did not reproduce. Built-in numbers were already encoded as native scalars. Added an independent payload and reconstruction check alongside the typed arithmetic and store controls.
- All 176 targeted tests, package typing, Ruff and private import checks passed. The maintainer accepted the direction and delegated follow-up. Check the final revision on CI before merge.

## 2027-01-02 — Codex / integration

Verified [#192](https://github.com/wx-ys/pynbody-extras/pull/192) (`1644c849`) in the history of `1c9f09d0`. The integrated rerun passed [the replay integrity tests](../../../tests/test_replay_integrity.py) and [the publication atomicity tests](../../../tests/test_publication_atomicity.py). Closed at the documented scope.
