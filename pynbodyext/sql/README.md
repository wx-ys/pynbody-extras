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
