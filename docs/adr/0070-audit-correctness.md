# ADR-070 · Preserve scientific identity through evaluation and native dispatch

[简体中文](0070-audit-correctness.zh-CN.md) · [TASK-0030](../work/TASK-0030/en.md)

Proposed for maintainer review. Keep the current layers and extension owners.

A session key identifies a live input for its lifetime. Explicit stable keys
continue to govern intentional reuse. Recipes must preserve observable operand
order, typed parameters, physical scales and filter scopes during replay.
An optimization may only combine equivalent computations. A failed execution
must unwind mutations and must not publish a successful cache entry.

Use independent numerical references for changes at the native boundary.
A self-gravity traversal must open a cell containing the target. Subdivision
must terminate even if all coordinates coincide. Keep the public bindings,
supported source fallbacks and the two estimators in ADR-068.

For affected calculations, recompute from original inputs in a fresh store.
There is no automatic repair of previously saved scientific values. No
historical files or user databases are rewritten by this change.
