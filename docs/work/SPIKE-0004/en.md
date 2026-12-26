# SPIKE-0004 · Review deferred import cycles and ORM transaction boundaries

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Outcome

The review identified the runtime cycle. [ADR-032](../../adr/0032-flat-packages-and-sql-backends.md) and [PR #72](https://github.com/wx-ys/pynbody-extras/pull/72) subsequently moved execution into the engine.

[PR #64](https://github.com/wx-ys/pynbody-extras/pull/64) merged on 2026-12-16 (`21ae176`). [Verification](handoff.md)

## Context

The [architecture map](../../design/architecture.md) records eight deferred groups and zero explicit startup cycles at `30d8098`. Database also uses internal ORM operations for input creation, validation and load preparation.

## Acceptance and verification

- [x] Compare `python tests/import_graph.py --cycles` with `--eager --cycles`. Choose one group and identify its caller and owner.
- [x] Trace one transaction from read to rollback and reopen. Preserve lazy imports, read-only enforcement and recovery. Propose an isolated change and the corresponding cycle inventory reduction for review.

## Original proposal

`runtime.engine.EvalEngine.run` needs `persistence.try_capture_input` when a SimSnap arrives without captured facts. In the other direction `persistence.execute` builds the engine. Move only that execution entry to `engine.py` and migrate both callers in `nodes/mixins.py` and `database/database.py` together. Keep the local import in the mixin. Leave the weak catalogue reference, provider default, cache hits, pre-transform capture, `_saved_input` and provenance intact. A factory or another forwarding module would add a third owner. The two affected cycle inventory entries should then disappear, taking eight groups to seven. Check session-only and file-backed runs, manual save, cache reuse and optional imports before approval.

`Database._description_in` reads InputInfo and obtains DataObject in the caller's Session. Replay decodes the referenced selection before the repository validates the hierarchy. The view then checks the root, count, digest and selection binding. The caller can roll back the entire observation. Registering a root and writing the exact view with BEGIN IMMEDIATE have distinct lifetimes. A payload can also outlive metadata confirmation. Preserve the explicit recovery receipt and keep particle IO outside the transaction. This review leaves those boundaries and imports unchanged.
