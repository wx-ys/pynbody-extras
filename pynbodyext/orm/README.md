# Track inputs, recipes and runs

[中文](README.zh-CN.md) · [Package map](../README.md) · [Contracts](REFERENCE.md) · [Maintenance](AGENTS.md)

Start with [Database](../database/README.md) for routine saves and lookups.
Use `AnalysisRepository` to manage metadata, bind project loaders or choose
among named [result stores](../calculate/store/README.md).

| Question | Where to look |
| --- | --- |
| Which simulation, output and particles? | [Simulation, Timestep, DataObject and Selection](models.py) |
| How can I reconstruct that input? | [DataLocation and loaders](loading.py), [selection replay](selections.py) |
| What ran and which version did it produce or reuse? | [Recipe, Run and ResultLink](models.py), [AnalysisRepository](repository.py) |
| How do I replay a root input job or run a series of measurements? | [JobSpec](jobs.py), [run_study and StudyReport](study.py) |

## Record one measurement

Given a snapshot called `snapshot_099` in the current directory, register its
logical identity and local path. This example keeps metadata and values in
separate SQLite files.

```python
from pathlib import Path

import pynbody
from pynbodyext.calculate import LogicalSnapshotIdentity
from pynbodyext.orm import AnalysisRepository
from pynbodyext.properties import ParamSum
from pynbodyext.sql import SQLAlchemyResultStore

payloads = SQLAlchemyResultStore("sqlite:///payloads.sqlite")
repo = AnalysisRepository(
    "sqlite:///metadata.sqlite",
    stores={"results": payloads},
    loaders={"default": pynbody.load},
)
try:
    data = repo.register_input(
        LogicalSnapshotIdentity("project", "simulation", "099"),
        location=str(Path("snapshot_099").resolve()),
    )
    recorded = repo.run_input(ParamSum("mass"), data.id, store_name="results")
    assert repo.fetch_result(recorded.run.id).store_ref == recorded.result.store_ref
finally:
    repo.engine.dispose()
    payloads.engine.dispose()
```

Each invocation creates a new `Run`. Two successful runs can point to the same
version through their `ResultLink` rows when the second call reuses the first.
Reopen with the same loader and store bindings. Change the input revision if
the particle data changes.

For an already loaded snapshot,
`repo.run(calc, sim, sim_identity=provider, store_name="results")`
resolves its identity once. Registration, computation
and the pinned result share that revision. A partial load such as `take=`
requires a logical identity with a dedicated loader that reproduces the same
particles in order. An unaddressed partial load is rejected before registration.

`repo.fetch_result(run_id)` checks the association and reads the exact linked
version once. `audit()` and `finish_run()` still check that the version exists
without decoding its scientific value.

When managing a run yourself, `repo.begin_run(...)` returns the committed
attempt with its input, recipe and any selected location or particle selection
available after the session closes. Keep its ID and call `repo.get_run(run.id)`
to see later status changes. Only finish an interrupted attempt with its
exact pinned receipt.

When sharing a file or server with `Database`, leave its runs to
[`Database.recover`](../database/REFERENCE.md). The repository rejects attempts
to finish or fail those runs independently. A pending version remains available
for pinned inspection. Wait for confirmation before linking it to an ORM run.

## Repeat a measurement on a particle family

For a snapshot with dark matter, insert this example after `register_input`
in the `try` block above.

```python
from pynbodyext.orm import SelectionSpec

root = repo.load_input(data.id)
selection = repo.register_selection(root, SelectionSpec.family("dm"))
recorded = repo.run_selection(ParamSum("mass"), selection.id, store_name="results")
```

Keep `selection.id` to repeat the same request. Each run reloads the root
and checks the selected particles before reusing a result. Use
`SelectionSpec.indices([...])` for ordered root indices or
`SelectionSpec.filter(calculator)` for a reproducible filter.
