# SPIKE-0005 · Locate the owner of logical snapshot v1 identity decoding

[TASK-0004](https://github.com/wx-ys/pynbody-extras/blob/aef4c7089f47f0a9febbe52ba8ded43fbaba27de/docs/work/TASK-0004/en.md) · [Handoff](handoff.md)

## Open decision

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged the comparison.
The maintainer still needs to decide whether to share the seven-field split.
[Snapshot identity](../../../pynbodyext/calculate/runtime/sim_identity.py),
[sample labels](../../../pynbodyext/calculate/sample.py) and [ORM loading](../../../pynbodyext/orm/loading.py)
handle the layout separately. The compatibility differences are recorded below.

## Context

Runtime, SampleTable and ORM read the logical snapshot v1 tuple layout. Compare their assumptions using `tests/test_logical_snapshot_identity.py` and `tests/test_sim_identity_store.py` before changing a shared decoder.

## Acceptance and verification

- [x] Compare typed IDs, revisions, aliases, malformed inputs and pinned historical references. Document exact error boundaries and stable digests.
- [x] Identify the smallest shared rule. Separate domain validation in ValueCodec, Study export, frame replay and output lookup. Record a review proposal without migrating persisted data.

## Proposed boundary

`runtime.logical_identity.LogicalSnapshotIdentity.signature` owns the seven-element root. Keep its tag, field order and root length together. If approved, expose just the structural split of root fields and suffix there. All three consumers must move together. A common strict validator would change two policies.

| Reader | Preserved behavior |
| --- | --- |
| `runtime.persistence.capture_input` | A partial root uses the seven-field logical marker with a nondefault loader or falls back to session scope. No file verification. |
| `sample._default_name` | Display JSON fields 2 through 6 and optional view suffix. A short tuple can display the basename `v1`, a numeric timestep can be printed and a malformed digest does not prevent a halo label. |
| `orm.loading.parse_input_identity` | Reject incomplete roots, blank or non-string IDs, invalid revisions, non-normalized local paths, unsupported suffixes and digests other than 16 lowercase hexadecimal digits. Keep the original number type. |
| Typed store and consumers | `sim_identity_key` separates int, float, bool and str and equates the two float zeros. ValueCodec owns values, Study cells check UUID, input and recipe, frame replay checks the root and count, output lookup checks the version and cache key. |

Equivalent location aliases share an identity. Revision and loader changes select new keys, while pinned old receipts retain their values. No changes to historical JSON, row names, schemas or display fallback. The typed Database replay checks use ADR-006 independently of this proposal.
## Review outcome

The maintainer approved a shared strict decoder for the runtime, SampleTable and ORM in the target architecture review. [ADR-108](../../adr/0108-scientific-inputs-and-execution.md) records the decision. [FEAT-0099](../FEAT-0099/en.md) adds the observed partial root range ahead of the view. The table above describes the earlier implementation. Keep the typed keys, original receipts and domain-specific checks.
