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

An existing analysis database must contain the tables required by the current version. A confirmed Pipeline result needs an index covering all declared outputs. An incomplete layout fails explicitly. Preserve the original file and recompute unsupported results from the source snapshots in a new database. See [ADR-068](../../docs/adr/0068-scientific-inputs.md).

The name `"mass"` identifies one calculator signature for this input.
`db.snapshots[key].results["mass"]` follows the current version after reopening.
`db.fetch(first)` looks up the exact saved version, even after a refresh.
The count and preview of `snap.results` hide writes awaiting confirmation.
A low-level store can still publish a version without a summary. It appears
as `summary unavailable`.

Choose a new calculator or filter when you change a measurement. Lookups such
as `snap.results[mass]`, `db.results.where(calculator=mass)` and
`snap.members[aperture]` check live parameters before matching. This also
applies to filters and transforms nested in a scope. For an earlier definition,
pass its saved `CalculatorSignature` to `snap.results` or its readable recipe
key to `db.results.where(calculator=key)`. Use `db.fetch(first)` to pin a
particular result version.

The payload of `mass.to_signature()` is read-only. Use
`mass.to_signature().as_dict(full=True)` for an editable copy. Editing the
copy leaves existing lookups and future refreshes on the original recipe.
If an older release saved a value under an edited signature, recompute the
affected quantity from its original particles with `mode="refresh"`. Earlier
pinned versions keep their recorded values.

| Mode | When to use it |
| --- | --- |
| `manual` | Compute only, with the option to call `.save()` later. This is the default without a database. |
| `auto` | Reuse a hit or compute and save on a miss. Passing `database=db` selects this by default. |
| `refresh` | Compute and save a new version. Use this or a new input revision after editing particles in place. |

## Compare registered snapshots

A study checks its bindings by column and prepares the roots it needs before
starting any runs. In auto mode each cell still reads the current cache pointer
at execution. The calculator is verified again after a project loader returns. Use `collect()`
to capture a set of exact saved versions without loading particles.

Read the saved masses without loading particles. The column masks missing
values, and each selector identifies one missing measurement.

```python
with Database("analysis.sqlite") as db:
    study = db.study(objects=db.snapshots, calculations={"mass": mass})
    table = study.collect(missing="keep")
    print(table.column("mass"))
    missing = table.cells(status="missing")
```

While the database is open, inspect `study.plan()` before calling
`study.run(cells=missing)`. The run returns a new table with unselected cells
marked `not_run`. Call `study.collect()` again for a complete view.
Each access to `study.calculations` returns independent signatures. Use
`study.bind_calculators({"mass": mass})` to supply a live implementation
matching a saved signature.

## Find a saved image or volume

For a database containing one matching volume, examine its axes and units
before choosing whether to load the field.

```python
with Database("analysis.sqlite", read_only=True) as db:
    hit = db.volumes.filter(snapshot=99, method="cic", field="values").one()
    print(hit.metadata["axes"], hit.metadata["fields"]["values"])
    summary = db.describe(hit.ref)
    # Fetch only when needed. A Pipeline receipt identifies the whole result.
    value = db.fetch(hit.ref).value
    for key in hit.output_path:
        value = value[key]
```

`db.images`, `db.volumes` and `db.observations` browse confirmed current
versions. Each hit pins its exact version. Pass a timestep ID, path basename or
registered root handle to `snapshot`, or use `objects` for exact input handles.
`field` names a stored field or scientific map. Use `band` for a linear channel.
`db.describe(ref)` includes `viz` for a direct product and `viz_outputs` for
named Pipeline products. Older summaries without these keys stay outside these
views. Browsing reads SQL metadata only.

By default, values stay inline. To use external arrays, pass
`codec=viz.HDF5Storage(directory)` from [`pynbodyext.viz`](../viz/README.md) when writing and
reading. Use `storage="hdf5"` to find external products. A read-only connection
can inspect the summaries without a codec or access to the external files.

## Follow a result back to its input

- Browse [snapshot handles](objects.py) and [named outputs](result_queries.py) with `db.results.where(...)`. Calling `snap.load()` requires the original particles and a suitable loader.
- Inspect the [particle sets](members.py) used by a saved measurement, or repeat measurements across registered objects with a [Study](study.py).
- If metadata confirmation fails, keep both fields from the exception. After fixing the cause and verifying the version, call `db.recover(error.result_ref, operation_id=error.operation_id)`. A receipt alone targets only the producer.
- Use `db.bind_alias(ref, name="mass")` to name a confirmed recipe without a new version. The name follows refreshes. Keep the pin for the original measurement.

Choose a SQLite path or PostgreSQL URL in the [backend guide](../sql/README.md).
Each database maintains its own history.
