# ADR-063 · Shared scientific lookups and preparation

[简体中文](0063-scientific-lookups.zh-CN.md) · [TASK-0021](../work/TASK-0021/en.md)

## Decision

Keep the calculator order and existing extension protocols. Use the node's live check before a calculator supplies a key for registration, lookup or reuse. A stored signature, a pinned reference and a completed result describe history. Their identities must remain readable after the caller changes a live object. Keep an input revision fixed through one invocation. Do not change the storage format or migrate historical data.

Use the dependency traversal for validation and the node count. A new lightweight execution context starts empty. Child evaluation retains its normal cache, scopes and failure handling. Retain checks across user callbacks, snapshot loading, mutation and concurrent pointer changes. Verify and read one immutable version in one payload operation.

Apply the existing per-instance measure rule to subsets. Inherit the nearest explicit override for each axis. Changes on a child cannot affect its siblings. Resolve a measurement and its dependent densities under the same effective geometry and invalidate each affected service once. Keep particle membership and data caches separate.

Preserve missing samples, physical units and conversion context before array coercion. Separate unit conversion from display policy and promote floats before multiplying by large scale factors. Keep the two public entry families for plotting and camera-aware visualization. Assemble the requested objects once. Keep shared numerical functions below their adapters, including the historical names required for replay.

## Compatibility

Existing estimators, import order and public call signatures remain in place. Changing a signed parameter requires a new calculator. Remeasure affected old results from their original snapshots. Numeric inputs without units and ordinary empty-bin fill values continue to work.
