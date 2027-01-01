# Choose a SQL backend

[中文](README.zh-CN.md) · [Package map](../README.md) · [Database usage](../database/README.md) · [Extension guide and tests](AGENTS.md)

`Database` accepts a local file path, a SQLAlchemy URL string or a `sqlalchemy.URL`.
To use PostgreSQL from a checkout, run `uv sync --locked --package pynbodyext --extra postgres`.
Set `ANALYSIS_DATABASE_URL` to an existing database such as
`postgresql+psycopg://localhost/analysis`. Without that variable this example opens SQLite.

```python
import os

from pynbodyext import Database

target = os.environ.get("ANALYSIS_DATABASE_URL", "analysis.sqlite")
with Database(target) as db:
    print(db.database_id, db.path)
```

| Behavior | [SQLite](sqlite.py) | [PostgreSQL](postgresql.py) |
| --- | --- | --- |
| Target | Path or `sqlite:///analysis.sqlite` | `postgresql://` selects psycopg 3 |
| `db.path` | Absolute path for a file, `None` for memory | `None` |
| Read-only access | Read-only URI for an existing file | Read-only transactions |
| Consistent reads across pages | Explicit `BEGIN` before querying | `REPEATABLE READ` |
| Registration | `BEGIN IMMEDIATE` | Transaction-level advisory lock per schema |
| Maintenance | [WAL, checkpoints and online backups](../../docs/database.md#local-sqlite-journals-checkpoints-and-backups) | PostgreSQL administration tools |

The first writable open needs permission to create tables. Read-only opening
skips initialization. Each database keeps its own namespace and history.
Changing the URL leaves the data in place. On a new machine, make the recorded
snapshot paths accessible or bind a loader that can locate the particles.

## Inspect current results and saved versions

`SQLAlchemyResultStore.list_refs()` returns current cache addresses. Pass
`sim_signature=` to restrict the list to one input. Use `store.list_versions(ref)`
or `db.versions(ref)` for every pinned version of that address in insertion order,
including versions retained after cache invalidation.

When sharing the default tables with `Database`, current listings omit versions
awaiting metadata confirmation. A lookup of such an address raises `RuntimeError`
with the operation id so automatic reuse cannot trigger a replacement write.
Use `store.fetch(ref)` with a pinned receipt for inspection. If
`result.publication_pending` is true, recover the write with `db.recover(ref)`
and fetch it again before copying it. An interrupted reuse leaves the original
version available. Standalone stores and other table prefixes stay independent.

Each call uses one ordered cursor. The store reads the JSON of each record
to check its version and typed key before discarding its payload. SQLite reads
one row at a time. The PostgreSQL driver fetches small batches through a
server-side cursor. Large individual records can still use substantial memory,
and the returned list grows with the number of references. For metadata alone,
use `db.describe(ref)` on a pinned version with a saved summary.

PostgreSQL server-side cursors require a transaction. If you supply a SQLAlchemy
engine configured for `AUTOCOMMIT`, the store uses the default transaction
isolation only on the listing connection. SQLAlchemy restores the engine's
policy when the connection returns to the pool. SQLite keeps its original mode.

## Override one engine's policy

Limit the bind budget for batched metadata reads to test pagination.

```python
from pynbodyext import Database
from pynbodyext.sql import SQLiteBackend


class SmallBatches(SQLiteBackend):
    def bind_limit(self, connection):
        return min(100, super().bind_limit(connection))


with Database("analysis.sqlite", backend=SmallBatches()) as db:
    print(db.database_id)
```

`backend=` affects this engine and its sessions only. For a new dialect,
implement [SQLBackend](base.py) with a `dialect` matching the URL.
[SQLAlchemyResultStore](store.py) stores immutable versions and their current
pointers. High-level Database queries join these tables to metadata on one
engine. A standalone non-SQL store can implement the six
[ResultStore operations](../calculate/store/AGENTS.md) directly.
