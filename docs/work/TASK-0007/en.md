# TASK-0007 · Guard dependency boundaries and consolidate repeated operations

[中文](zh-CN.md) · [Progress and evidence](handoff.md) · [Architecture](../../design/architecture.md)

## Scope

Start from merged PR #63. Make one owner responsible for each repeated operation within the existing layers. Keep public imports, numerical results, query order, typed identities, stored bytes, failure boundaries, optional dependencies and transaction lifetimes stable.

## Acceptance

- [x] Rebuild the full and startup graphs. Exercise a new edge that previously hid inside a known cycle.
- [x] Compare real database, notebook and image callers. Migrate equivalent operations together. Retain independent validation at each trust boundary.
- [x] Exercise contributor tools against drift in an isolated checkout. Keep generated records synchronized.
- [x] Record alternatives, deletion costs, focused failures and subsequent passes. Run independent review and the integrated suite. Separate proposals needing human review from completed work.

## Review the changes

The [decision record](../../adr/0031-replay-and-display-boundaries.md) compares alternatives and explains what each shared rule protects. The [ownership map](../../design/architecture.md) identifies both the files and the first tests for parallel work.

- The dependency tests pin directed imports inside eight existing deferred cycles and detect eager optional imports even with all extras installed. Startup still has no explicit cycles.
- The runtime hooks now own parameter preparation for all three node roles. Both notebook styles share block iteration and dispatch. The individual styles retain their markup and escaping rules.
- Database operations size key batches on the caller's connection. Pending writes stay hidden until confirmation, including through the other spelling of floating zero. Typed identity checks reject conflicting records before replay or discovery. Stored bytes and schema are unchanged.
- The image layer aligns typed masks once and fits each named color scale once per draw. Recheck earlier plots that used one-sided named log bounds, named composite color bars, or typed binned masks with generic deconvolution or compositing.
- Work-item creation, validation and archiving share the same ID rules. Index publication now reads the queue itself and checks it again after replacing the file. Archiving checks for a reopened item before modifying history. Recheck the target branch when integrating concurrent worktrees.

## Review queue

Review the local core changes together with [TASK-0005](../TASK-0005/en.md). Decide the [runtime import direction](../SPIKE-0004/en.md) and [logical identity layout](../SPIKE-0005/en.md) separately. No execution entry point or parser has moved. [TASK-0006](../TASK-0006/en.md) still needs a matching TNG cutout and independent catalogue reference.
