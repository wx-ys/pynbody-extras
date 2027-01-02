# SPIKE-0005 · Handoff / 交接

## 2026-12-13 · Triage

- State: draft
- Done: Separated this review from PR #62. The evidence is in TASK-0004.
- Next: Compare typed IDs, revisions, aliases, malformed inputs and pinned historical references. Document exact error boundaries and stable digests.
- Blockers: Agree on the scope before changing core behavior or dependencies.

## 2026-12-13 · Compatibility review

- State: review. Shared decoding awaits maintainer approval.
- For `LogicalSnapshotIdentity(" P ", "sim", "099")`, SHA-256 of the UTF-8 typed identity key is `9e3b44d112d2b9a74c1286067d1759df2f1cc1c4a66da126ca49454df24a4d34`. The ordered particle digest of `[2, 0, 2]` is `31610abccf6fce13` on Windows x86-64. Preserve literal spaces and leading zeroes.
- 148 tests passed across `test_logical_snapshot_identity.py`, `test_sim_identity_store.py`, `test_selection_reads.py`, `test_database_member_recovery.py` and `test_orm_loading.py`. See [TASK-0007](../TASK-0007/handoff.md) for the separate receipt checks.

## 2026-12-26 · Proposal follow-up

- State: blocked
- Done: [PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged the comparison. The three readers still have distinct parsing rules.
- Blockers: A shared decoder needs a maintainer decision. Keep the compatibility evidence above when reviewing the proposal.
## 2027-01-02 · Target review

- State: review
- The maintainer confirmed the decoder and loading boundary in A1 and A6. See ADR-108 and FEAT-0099 for the decision and implementation. The full root and view digests above remain controls. The new partial range has its own ordered digest.
