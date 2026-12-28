# Maintain Database workflows

[Simplified Chinese](AGENTS.zh-CN.md) · [Package rules](../AGENTS.md) · [Contracts](REFERENCE.md) · [Usage](README.md)

[Database](database.py) coordinates calculation and persistence.
[Public exports](__init__.py) include the exceptions callers use for recovery.
The [ORM](../orm/AGENTS.md) owns loader and store bindings and metadata transactions.
The [SQL layer](../sql/AGENTS.md) owns dialect policy and consistent read snapshots.

| Change | Source files | Tests to run first |
| --- | --- | --- |
| Save a version, reuse it or recover a receipt | [database.py](database.py), [_receipts.py](_receipts.py), [models.py](models.py) | [Modes and reopening](../../tests/test_database.py), [interrupted saves](../../tests/test_database_member_recovery.py) |
| Browse inputs and bind catalogue objects | [objects.py](objects.py), [catalogues.py](catalogues.py) | [Catalogues](../../tests/test_database_catalogues.py), [selection replay](../../tests/test_selection_reads.py) |
| Record a particle set and replay its frame | [member_models.py](member_models.py), [member_storage.py](member_storage.py), [members.py](members.py), [selection_frames.py](selection_frames.py) | [Members](../../tests/test_database_members.py), [frames](../../tests/test_member_frames.py) |
| Match declared recipes to saved outputs | [recipe_queries.py](recipe_queries.py), [result_queries.py](result_queries.py), [_query_batch.py](_query_batch.py) | [Discovery](../../tests/test_database_result_queries.py), [bind limits](../../tests/test_database_bind_limits.py) |
| Freeze a study, follow a main branch or reuse particles | [study.py](study.py), [trees.py](trees.py), [particle_cache.py](particle_cache.py) | [Pinned receipts](../../tests/test_study_receipt_reads.py), [branches](../../tests/test_branch_study.py), [particle isolation](../../tests/test_particle_cache.py) |

Run `python -m pytest` with the relevant test paths from the repository root.

- Keep particle IO and calculator execution outside write transactions. Metadata browsing must avoid particle loads and payload decoding.
- Keep pending saves private until confirmed. Recovery requires a pinned receipt. A current cache entry cannot identify an interrupted write.
- Use one connection and read snapshot across pages. Reserve space for fixed parameters and each component of a composite key when batching.

## Query and write boundary

Database constructs member and catalogue collections for inputs. Read-only hits share
[Matches](objects.py). [Members](members.py) capture the producer at execution and pin
a parent only for a unique origin. [Storage](member_storage.py) consumes that address.
Use result discovery to query confirmed uses. Catalogue batches commit per object.
After an interruption successful objects stay visible. Retries preserve order and keys.
Check [batch registration](../../tests/test_database.py) and [cycles](../../tests/test_package_layers_contract.py).

Use `table.timeline.cells_for_label(label)` for a single pass keyed by snapshot and subhalo.
Distinguish filtered points, unknown membership, failure and a successful null value.
Only actual observations can carry pinned receipts. Check [reopening and gaps](../../tests/test_branch_study.py)
and [downstream use](../../tests/test_particle_history_integration.py).
