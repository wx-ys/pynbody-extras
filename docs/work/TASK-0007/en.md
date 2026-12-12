# TASK-0007 · Guard dependency boundaries and consolidate repeated operations

[中文](zh-CN.md) · [Progress and evidence](handoff.md) · [Architecture](../../design/architecture.md)

## Scope

Start from merged PR #63. Make one owner responsible for each repeated operation within the existing layers. Keep public imports, numerical results, query order, typed identities, stored bytes, failure boundaries, optional dependencies and transaction lifetimes stable.

## Acceptance

- [ ] Rebuild the full and startup graphs. Exercise a new edge that previously hid inside a known cycle.
- [ ] Compare real database, notebook and image callers. Migrate equivalent operations together. Retain independent validation at each trust boundary.
- [ ] Exercise contributor tools against drift in an isolated checkout. Keep generated records synchronized.
- [ ] Record alternatives, deletion costs, focused failures and subsequent passes. Run independent review and the integrated suite. Separate proposals needing human review from completed work.
