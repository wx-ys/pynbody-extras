# Maintain SQLAlchemy backends

[Simplified Chinese](AGENTS.zh-CN.md) · [Package rules](../AGENTS.md) · [Connection examples](README.md) · [ADR-032](../../docs/adr/0032-flat-packages-and-sql-backends.md)

## Select and configure an engine

- [Public imports](__init__.py) expose the backend classes and the SQL result store to Database and standalone callers.
- [base.py](base.py) defines `SQLBackend`. Its `open_engine` returns a Database-owned engine and optional local path. Reject invalid options and enforce read-only access on every connection. Callers retain ownership of engines they supply to standalone adapters.
- [backends.py](backends.py) resolves the URL and engine-local `backend=` override. Use `backend_for(session.connection())` in an active Session to preserve the caller's transaction.
- Compare [sqlite.py](sqlite.py) and [postgresql.py](postgresql.py). Load the optional PostgreSQL driver when opening the engine. Keep scientific modules independent of SQLAlchemy.

## Preserve transaction and storage contracts

1. Reserve writes with `begin_registration` before checking and inserting. Call `begin_snapshot` before the first read of a paged query. Get `bind_limit` from the active connection. The caller commits or rolls back.
2. Return an idempotent insert from `insert_once` that supports `values` and `returning`. Verify ORM queries, foreign keys, uniqueness constraints and `UPDATE RETURNING`. Check [types.py](types.py) for 64-bit tree pointers and long typed identity keys.
3. Keep `replace_pointer` in the same transaction as the immutable version write in [store.py](store.py). Verify rollback and reopening.

## Run backend tests from the repository root

```sh
python -m pytest tests/test_sql_backends.py tests/test_sql_workflows.py tests/test_sql_store.py
python -m pytest tests/test_sqlite_initialization.py tests/test_database_journal.py
```

The [backend](../../tests/test_sql_backends.py) and [workflow](../../tests/test_sql_workflows.py)
tests add PostgreSQL when `PYNBODYEXT_TEST_POSTGRESQL_URL` is set. Use a dedicated
test database and a role that can create schemas. The fixture creates and drops
a random schema per case. Keep credentials in the environment.
