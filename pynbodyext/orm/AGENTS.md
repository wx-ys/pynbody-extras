# Maintain the metadata repository

[Simplified Chinese](AGENTS.zh-CN.md) · [Package rules](../AGENTS.md) · [Contracts](REFERENCE.md) · [Usage](README.md)

[AnalysisRepository](repository.py) owns the store and loader bindings.
Keep mapped types and run receipts accessible through the [public imports](__init__.py).
The [SQL layer](../sql/AGENTS.md) configures engines, locks and dialects.
Keep standalone ORM table creation independent of [Database](../database/AGENTS.md) tables.

| Change | Source files | Tests to run first |
| --- | --- | --- |
| Register inputs, recipes and catalogue keys | [models.py](models.py), [catalogues.py](catalogues.py), [repository.py](repository.py) | [Associations](../../tests/test_orm_associations.py), [catalogues](../../tests/test_orm_catalogues.py) |
| Load a root or replay a particle selection | [loading.py](loading.py), [selections.py](selections.py) | [Loaders](../../tests/test_orm_loading.py), [selections](../../tests/test_orm_selections.py) |
| Record invocation context, status or a receipt | [environment.py](environment.py), [records.py](records.py), [repository.py](repository.py) | [Context](../../tests/test_orm_environment.py), [recovery](../../tests/test_orm_associations.py) |
| Replay a job or report a serial study | [jobs.py](jobs.py), [study.py](study.py) | [Job manifests](../../tests/test_orm_jobs.py), [reports](../../tests/test_orm_study.py) |

Run `python -m pytest` with the relevant test paths and
[initialization tests](../../tests/test_sqlite_initialization.py).

- Recheck missing input and recipe keys inside the registration transaction before inserting. Preserve a caller-supplied Session's transaction and identity map.
- Commit the running row before loading particles or calculating. Save the payload independently. Commit success and its `ResultLink` together.
- After a metadata failure, check the run status before calling `finish_run` with the exact pinned receipt. Unlinked versions are only candidates.
