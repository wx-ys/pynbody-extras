# ADR-093 · Restore temporary measurement frames

[简体中文](0093-measurement-frames.zh-CN.md) · BUG-0029 · Adopted under delegated project review, 2027-01-01

This revises the standalone lifetime in [ADR-022](0022-pipeline-transform-scopes.md) and the postprocessor cleanup rule in ADR-014. A bound transform is temporary by default. The measurement borrows a frame from entry through filtering, computation and materialization. The engine captures borrowed array views and unwinds handles in reverse order before another operand runs. A postprocessor has the same rules as its source. A successful standalone transform delivers its handle to the caller. A failed direct native compound handoff rolls back the tracked fields to their entry values, including edits made in a failing delivery callback. Explicit retention remains available through `revert=False`. A fully retained standalone chain keeps its original target and live views. Temporary steps cannot undo a preceding retained handle.

## Failure and ownership

Register cleanup before applying a transform and record each returned handle before accounting or wrapping. Per-bin evaluation finishes cleanup while its node is still active. Progress callbacks may fail, including on entry to the revert phase. Always attempt restoration. Keep a primary measurement failure and annotate secondary failures. A failed cleanup or unknown partial mutation prevents further sibling evaluation and publication. After a failed cleanup, discard the affected input or verify its state before reuse. Custom extensions remain responsible for restoring any writes made before returning a handle.

## Scientific and storage consequences

Inverse arithmetic can lose particle separations. Before a native translation or rotation, check the loaded target fields and save their affected rows. On failure during entry, restore those values and the previous handle. On a normal temporary exit, use the native inverse for lazy fields, changed units or explicitly edited fields. Restore unedited fields from their saved values. Each live step needs space for its affected rows and a temporary comparison for one field. Exclusive access to the mutable snapshot remains the caller's responsibility.

Version affected measurement recipes so automatic reuse cannot silently carry a previous frame into a new measurement. Pinned receipts keep the old values and units. Recompute to obtain the revised result. This change does not alter periodic wrapping or authenticate past measurements.

See the [measurement](../../tests/test_measurement_frames.py), [failure injection](../../tests/test_transform_exit_safety.py), [native](../../tests/test_transform_entry_restore.py) and [version](../../tests/test_measurement_scope_versions.py) controls.
