# BUG-0028 · Reject invalid result writes and preserve successful null samples

[Handoff](handoff.md) · [Store contract](../../../pynbodyext/calculate/store/REFERENCE.md) · [Pinned cells](../../adr/0011-sample-cell-references.md)

## Scope and reproduction

Review L15.42, stages 0 and 1A (R06, R07 and W05). Build regression controls before changing the owning write and sample paths. A two-particle snapshot has masses 1 and 3 solar masses and x coordinates 10 and 20 kpc.

- A pipeline with an absent field under `collect` or `collect_partial` leaves the automatic store empty. A manual write makes a later read look successful.
- Saving the mass sum under the x recipe makes a later position sum return 4 solar masses instead of 30 kpc.
- A cell measured as `None` gets replaced by 8 and a different receipt on fill after an external refresh.

## Decision and acceptance

- [x] Refuse failed roots, collected errors and unverifiable or conflicting execution identities before encoding, publication or database registration. Compare the frozen recipe and typed input with the execution node and captured input. Keep explicit stable aliases for fresh session inputs with the original provenance. Verify a saved receipt when present.
- [x] In memory and SQLite, verify the previous current pointer, pinned versions, counts and member metadata survive rejection. Preserve successful nulls, including retained named outputs, and valid repeat saves. Keep old versions readable.
- [x] Only absent or failed sample cells are eligible for filling. Preserve present nulls and their receipts through selection and JSON. Leave ambiguous historical nulls untouched. Keep explicit refresh available.

No schema migration, history rewrite, change to scientific methods, cache equivalence, recovery protocol or new import API. Failures remain available to the caller for diagnosis. Verify focused regressions, store and database integration, repository checks and the full suite. Record results and remaining review in the handoff.

## Implementation for review

Use `ResultRecord.validate_write` as the shared, side-effect-free check for the database and record encoder. It returns a copy of the write inputs and the executed recipe, leaves backend policy to the store and keeps the database independent of private calculator imports.

Preserve the execution input even when the direct engine has no reload description. Compare runtime keys with typed booleans, equivalent numbers and matching NaNs. Capture the result metadata, named slots and root mapping before validation. Do not copy bulk scientific buffers. The caller must keep the source stable during capture and avoid in-place edits to shared data until the save completes.

[ResultRecord](../../../pynbodyext/calculate/store/base.py) checks the execution and address before invoking the codec. [Database](../../../pynbodyext/database/database.py) runs the same checks before staging metadata. [SampleTable](../../../pynbodyext/calculate/sample.py) uses the value mapping and recorded failures to decide whether to fill a cell. A measured null needs no new sentinel or schema. The checks cannot authenticate arbitrary payload edits or correct a collision between two valid recipes.

See [write regressions](../../../tests/test_result_writes.py), [member recovery](../../../tests/test_database_member_recovery.py) and [sample recovery](../../../tests/test_sample_recovery.py). The owner delegated this contract decision to the implementer under the approved refactoring plan. Adopt the contract above and gate integration on the checks. No independent human code review is recorded.

## Integration

Merged in [#188](https://github.com/wx-ys/pynbody-extras/pull/188) at `e28811a5`. Both stores reject inconsistent writes before encoding. A successful null remains available to a recovered sample. See the [integrated checks](../../design/measurement-replay.md).
