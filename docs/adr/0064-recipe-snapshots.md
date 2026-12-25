# ADR-064 · Ownership of recipe snapshots and numerical inputs

[简体中文](0064-recipe-snapshots.zh-CN.md) · [TASK-0022](../work/TASK-0022/en.md)

## Decision

A signed recipe owns its JSON tree. Reject edits through the read-only payload, including nested dictionaries and lists. Use `as_dict()` to obtain a detached editable tree. Input mappings remain the caller's property. Preserve the public constructor, stable and session keys, historical JSON, output order and diagnostic paths. Tests that simulate editing a Study definition must edit an export and also check that direct writes are rejected. Keep the registration race test.

Validate transform settings under the same rules as their encoded state. Share completed work only within one preparation, never across user callbacks, loads, particle mutations, registry changes or transactions. Preserve identity checks on independent calls and light execution's exception and rollback behavior.

A supplied physical target converts a quantity with units, including image edges. Reject incompatible labels and conflicting contexts. Bare numbers can acquire labels. Handle missing and nonfinite data before numerical reduction. Unweighted interpolation can share overflow protection. Weighted estimators and discrete selection rules keep their definitions. Existing results are never rewritten here.
