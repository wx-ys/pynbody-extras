# Save, reuse and recover results

[中文](README.zh-CN.md) · [Package map](../README.md) · [User guide](../../docs/database.md) · [Contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

Given a complete snapshot `sim` loaded from a file, save the total mass and
check that the next call reuses the same version. The
[standalone example](../../examples/save_results.py) creates its own snapshot.

```python
from pynbodyext import Database
from pynbodyext.properties import ParamSum

mass = ParamSum("mass")
with Database("analysis.sqlite") as db:
    first = mass.run(sim).save(db, name="mass")
    cached = mass.run(sim, database=db)
    assert cached.from_store and cached.store_ref == first
    original = db.fetch(first)
```

The name `"mass"` identifies one calculator signature for this input.
`db.snapshots[key].results["mass"]` follows the current version after reopening.
`db.fetch(first)` looks up the exact saved version, even after a refresh.

| Mode | When to use it |
| --- | --- |
| `manual` | Compute only, with the option to call `.save()` later. This is the default without a database. |
| `auto` | Reuse a hit or compute and save on a miss. Passing `database=db` selects this by default. |
| `refresh` | Compute and save a new version. Use this or a new input revision after editing particles in place. |

## Follow a result back to its input

- Browse [snapshot handles](objects.py) and [named outputs](result_queries.py) with `db.results.where(...)`. Calling `snap.load()` requires the original particles and a suitable loader.
- Inspect the [particle sets](members.py) used by a saved measurement, or repeat measurements across registered objects with a [Study](study.py).
- If metadata confirmation fails, inspect `DatabasePersistenceError.result_ref`. After fixing the cause and verifying that the version exists, call `db.recover(ref)` with that exact receipt.

Choose a SQLite path or PostgreSQL URL in the [backend guide](../sql/README.md).
Each database maintains its own history.
