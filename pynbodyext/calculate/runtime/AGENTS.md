# Maintaining calculator execution

[Simplified Chinese](AGENTS.zh-CN.md) · [Calculator guide](../AGENTS.md) · [Execution path](README.md)

- [engine.py](engine.py) creates and runs the engine. Keep [persistence.py](persistence.py) focused on input capture, particle index validation and overlap. Preserve the dependency direction in [ADR-032](../../../docs/adr/0032-flat-packages-and-sql-backends.md).
- `EvalEngine` defaults to process-local object identity. High-level calls normally try [snapshot_identity](sim_identity.py). Explicit transient stores retain session identity. Prevent a partial file load from sharing the identity of a full snapshot.
- For execution changes, verify [input capture and snapshot lifetime](../../../tests/test_database.py), [reuse](../../../tests/test_store_reuse.py) and [error handling](../../../tests/test_calculate_runtime.py). The engine passes `_saved_input` into `run` and records `_save_input` on the result. For transform changes, cover [nested branches and restoration failures](../../../tests/test_pipeline_branch_scopes.py).

Declare run options in [options.py](options.py) and check the [public API contract](../../../tests/test_calculate_contract.py).
See [sim_identity.py](sim_identity.py) for snapshot addresses and [logical_identity.py](logical_identity.py) for user-defined identities.
