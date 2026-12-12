# SPIKE-0005 · Locate the owner of logical snapshot v1 identity decoding

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Context

Runtime, SampleTable and ORM read the logical snapshot v1 tuple layout. Compare their assumptions using `tests/test_logical_snapshot_identity.py` and `tests/test_sim_identity_store.py` before changing a shared decoder.

## Acceptance and verification

- [ ] Compare typed IDs, revisions, aliases, malformed inputs and pinned historical references. Document exact error boundaries and stable digests.
- [ ] Identify the smallest shared rule. Separate domain validation in ValueCodec, Study export, frame replay and output lookup. Record a review proposal without migrating persisted data.
