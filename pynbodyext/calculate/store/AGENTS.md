# Maintaining result stores

[Simplified Chinese](AGENTS.zh-CN.md) · [Calculator guide](../AGENTS.md) · [Store contracts](REFERENCE.md) · [Usage](README.md)

- Subclass [ResultStore](base.py) and implement `_put`, `_get_by_key`, `_delete`, `_list`, `_get_version` and `_list_versions`. Use the in-memory implementation as an example. [SQL](../../sql/AGENTS.md) owns drivers and dialects.
- Each successful save atomically appends a version and advances the current pointer. Deletion invalidates only that pointer. The [version tests](../../../tests/test_result_versions.py) cover pinned receipts, rollback and reopening.
- [identity.py](identity.py) preserves input identity types. [codec.py](codec.py) preserves numerical structure and units. Run the [identity tests](../../../tests/test_sim_identity_store.py) and [codec tests](../../../tests/test_result_store.py). Store keys require the full calculator hash. Display names and short hashes cannot replace it.

The [catalog](catalog.py) looks up recipes by label or unique hash prefix. An [external file reference](external.py)
stores a descriptor. Callers retain responsibility for the file contents across versions.
