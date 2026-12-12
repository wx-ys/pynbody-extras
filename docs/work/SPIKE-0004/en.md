# SPIKE-0004 · Review deferred import cycles and ORM transaction boundaries

[中文](zh-CN.md) · [TASK-0004](../TASK-0004/en.md) · [Handoff](handoff.md)

## Context

The [architecture map](../../design/architecture.md) records eight deferred groups and zero explicit startup cycles at `30d8098`. Database also uses internal ORM operations for input creation, validation and load preparation.

## Acceptance and verification

- [ ] Compare `python tests/import_graph.py --cycles` with `--eager --cycles`. Choose one group and identify its caller and owner.
- [ ] Trace one transaction from read to rollback and reopen. Preserve lazy imports, read-only enforcement and recovery. Propose an isolated change and the corresponding cycle inventory reduction for review.
