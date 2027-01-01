# Save and reuse calculations

[中文](database.zh-CN.md) · [Runnable example](../examples/save_results.py) · [Main branch example](../examples/follow_branch.py)

Use a calculator to compute, a Result to inspect the output, and a Database to
save and find it. Database stores results and input descriptions in SQLite or
PostgreSQL. Particle files stay at their original locations.

A full `pynbodyext` installation includes SQLAlchemy. With the lightweight
`pynbodyext-core` distribution, enable its `store` extra to use Database. Pure
calculations do not require SQLAlchemy. In a repository checkout, `make setup`
prepares the project virtual environment.

## Choose a backend

Use `Database("analysis.sqlite")` for a local file. For PostgreSQL, install the
`postgres` extra, for example with `uv sync --locked --package pynbodyext --extra postgres`.
Set `ANALYSIS_DATABASE_URL` to an existing database such as
`postgresql+psycopg://localhost/analysis`. The first writable open creates tables
in the selected schema. Use a role with the appropriate permissions.

```python
import os
from pynbodyext import Database

with Database(os.environ["ANALYSIS_DATABASE_URL"]) as db:
    print(db.database_id)
```

A plain `postgresql://` URL selects psycopg 3. SQLAlchemy URL objects are also
accepted. Read-only opening skips schema setup and uses read-only transactions
on PostgreSQL. File journals, checkpoints and online file backups apply to
SQLite only. Switching the target does not copy any data.
[Backend extension points](../pynbodyext/sql/README.md).

An existing analysis database must have the current tables, even for read-only
access. Opening an incomplete schema raises `RuntimeError`. Preserve the original
database and recompute unsupported records from the input snapshots in a new
database. See [ADR-068](adr/0068-scientific-inputs.md).

The notebook examples through custom loader registration share one open `db`.
Replace the snapshot path and basename with yours. For an example that creates
its own data, run [save_results.py](../examples/save_results.py).

## Calculate, then save

```python
import pynbody
import pynbodyext as pe
from pynbodyext.properties import ParamSum

sim = pynbody.load('/data/snapshot_099')
sim.physical_units()
cc = ParamSum('mass')
res = cc.run(sim)

db = pe.Database('analysis.sqlite')
ref = res.save(db, name='total_mass')
snap = db.snapshots['snapshot_099']
saved = snap.results['total_mass']
print(saved.value)
print(saved.calculator)
particles = snap.load()
```

`Database(...)` initializes a new database. `save()` registers the input,
calculator signature and encoded result. It returns a pinned `RecordRef` which is
available as `res.store_ref`. You can save after the original particle object is
gone because `run()` captures the input identity and calculator signature.

`name` is optional. Use the calculator itself for an exact lookup:

```python
saved = snap.results[cc]
```

A name binds one calculator signature within one input. Reusing that name for a
different calculation raises a conflict. Display names and short hashes do not
control cache identity. `saved.calculator` is a runnable calculator when its
registered type can be reconstructed; otherwise it is `None`, while the value
and stored signature remain available.

## Replay a calculator and find its results

```python
from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.filters import Sphere

aperture = ParamSum("mass").filter(Sphere("30 kpc"))
key = aperture.signature_key
print(key)
assert CalculatorBase.from_key(key).to_signature().hash == aperture.to_signature().hash
matching = db.results.where(calculator=key)
```

In a fresh process, import the packages defining the trusted calculator classes
before replay. A key carries its parameters. It needs no previous database or
catalog. The store uses the original full hash. Lookup by key reads metadata and
does not run constructors. A lambda, a large array represented only by its digest,
a missing class or a changed version prevents replay. Use a registered calculator
with a stable `signature_name` and version changes for scientific changes.

The JSON signature uses schema `pynbodyext.calculator.signature/v2`.
Use `aperture.to_signature().as_dict(full=True)` for an editable copy of the
read-only signature data. Rebuild recipes that use v1 signatures or retired
calculator paths from trusted definitions. A pinned result can still be
read with `db.fetch(ref)` when its database and payload are supported.
See [ADR-067](adr/0067-framework-boundaries.md).

## Save a profile in stages

Work in the intended coordinates first. Here the snapshot is already centered
on the object of interest. Explicit saves take independent snapshots of the
current query cache.

```python
profile = Bin1D("r", vmin=0, vmax="30 kpc", nbins=30)
run = profile.run(sim, mode="manual")
mass = run.value["mass.sum"]
v1 = run.save(db)
density = run.value["density"]
stars = run.value.star["count"]
v2 = run.save(db)

print(db.describe(v2)["grids"])
assert db.fetch(v1).value.keys() == ["mass.sum"]
grid = db.fetch(v2).value
print(grid.keys(), grid.subsets["star"]["count"])
grid.plot("r", "density")
```

Each grid stores one set of axes and all measured fields, including dependencies
such as the cell measure. Inspect the field units with `db.describe(ref)` before
reading the arrays. `density` and `mass.density` both read `mass.sum.density`.
Subsets share the grid. An unmeasured quantity raises `KeyError` in a saved
version. A later save does not backfill earlier versions. Separate versions
can contain different fields, even when the calculator and object match.

For automatic caching, request the fields before execution. This also keeps
measurements inside any temporary transform. A lazy query after the run sees
the live particles in their current frame.

```python
x = Bin1D("x", vmin="-15 kpc", vmax="15 kpc", nbins=128)
y = Bin1D("y", vmin="-15 kpc", vmax="15 kpc", nbins=128)
image = (x @ y).with_active(["mass.sum", "count"])
ref_map = image.run(snap).store_ref
saved_map = db.fetch(ref_map).value
saved_map.imshow("mass.sum", cmap="magma")
saved_map.imshow("count", cmap="viridis")
```

A cache hit returns a detached `SavedBins`. An automatic save with no queries
may contain axes alone. To add a field to a live run, query it and save again.
To build a different set from particles, rerun in manual mode or declare it
with `with_active`. Changing that ordered list changes the calculator identity.
Old signatures without this list cannot reconstruct old eager measurements.
See the [design and scaling notes](design/calculator-data-2026-12-12.md).

## Let repeated calculations use the database

```python
with db.use(mode='auto'):
    first = cc.run(sim)
    again = cc.run(sim)
    assert again.from_store

    fresh = cc.run(sim, mode='refresh')
    assert fresh.store_ref != first.store_ref

old = db.fetch(first.store_ref)
versions = db.versions(first.store_ref)
```

| Mode | Read saved result | Save computed result |
| --- | --- | --- |
| `manual` | No | Only when you call `res.save()` |
| `auto` | Yes, if the exact input and calculation match | Yes, on a miss |
| `refresh` | No, recompute | Yes, as a new version |

Without a database or context, `cc.run(sim)` uses manual mode. `db.use()` defaults
to auto. An explicit `database=db` or a database object input defaults to auto
unless an applicable context supplies a mode. An explicit `mode` overrides it.

```python
res = cc.run(sim, database=db, mode='auto')

with db.use(mode='manual'):
    res = cc.run(sim)
    ref = res.save(name='total_mass')
```

A bare `save()` uses the current context or the Result's bound database. Without
either, pass `save(db)`. Closing a database leaves decoded values usable, but
further database operations require an open Database. Contexts restore outer
settings on exit, including after exceptions.

Every successful explicit save creates a new version. Auto hits reuse their
existing version; earlier receipts remain readable after refresh. A lookup such
as `snap.results[cc]` raises `KeyError` if absent and does not compute.

## Browse objects and reload particles

```python
db.snapshots                         # registered snapshots
snap = db.snapshots['snapshot_099']
snap.results                         # saved result summaries
snap.load()                          # pynbody particles
```

Collection displays show metadata without loading particles or decoding result
arrays. Results written through a low-level store for a registered input still
appear; missing summaries show `summary unavailable` without reading payloads.
Collections contain registered objects, not a scan of your data directory.
Two paths can have the same basename. If a name is ambiguous, inspect
`db.snapshots` and choose `db.snapshots[snap.key]` using the full key.

A database handle also works as calculator input:

```python
res = cc.run(snap)                    # lookup first; load only on a miss
```

Once the object's exact input is registered, a cache hit does not call its
particle loader. You can read saved results while the particle files are offline.
Raw `cc.run(sim, database=db)` cannot avoid loading you already performed yourself.

## Preserve an exact particle selection

```python
with db.use():
    selected_result = cc.run(sim[[2, 0, 2]])

snap = db.snapshots['snapshot_099']
selected = next(iter(snap.selections))  # this example has one registered selection
particles = selected.load()
assert len(particles) == 3
saved = selected.results[cc]
```

The stored selection preserves order and duplicates. Pynbody requires selected
particles to follow the root's family-block ordering; a cross-family interleaving
raises an error. Reloading checks the root count and selection identity. The
checks do not detect arbitrary same-count edits to particle data.

## Browse halos

The qualified adapter in this release supports `HaloNumberCatalogue`, whose
integer array assigns a halo number to each loaded particle. The following assumes
your `sim` provides a `grp` array and its catalogue includes halo ID 7:

```python
from pynbody.halo.number_array import HaloNumberCatalogue

catalogue = HaloNumberCatalogue(sim, array='grp', ignore=-1)
res = cc.run(catalogue[7])
res.save(db, name='halo_mass')

snap = db.snapshots['snapshot_099']
halo = snap.halos[7]
halo.results['halo_mass']
halo.load()
cc.run(halo)                          # a saved hit avoids particle loading
```

Keep the catalogue alive until saving so the library can capture its metadata.
For this adapter, saving a live Halo registers the catalogue with a
membership-derived revision. An unavailable or unsupported catalogue produces a
notice and leaves the saved object accessible through `snap.selections`.

You can instead name and register the catalogue yourself:

```python
cat = db.register_catalogue(snap, catalogue, name='groups', revision='v1')
halo = cat.halos[7]
```

`7` is the catalogue's original ID, not its row position. Registration copies the
already loaded membership array and lists IDs without materializing each halo.
Multiple catalogues or revisions require a full catalogue key or an explicit
default: `db.set_default_catalogue(snap, cat.key)`. An exact particle selection
can share cached results across catalogue namespaces when its identity matches.

Registration batches halo inserts. If a row violates an integrity constraint,
the adapter commits the halos accepted before that row in catalogue order
and raises `IntegrityError`. [Retry](../tests/test_catalogue_transactions.py)
with the same snapshot, catalogue name, revision and membership to reuse their
object IDs and finish the list. A conflicting membership for that revision
raises `ValueError`.

`cat.subhalos` and `halo.subhalos` browse registered subhalo metadata. Reloading a
subhalo requires an explicit saved selection binding. The number-array adapter
does not infer hosts or subhalo memberships. Other halo finders need qualified
adapters; the library does not guess their constructor options.

## Name simulations or bind a custom loader when needed

Default snapshot identity uses the absolute file path. For explicit scientific
identity, register a simulation, snapshot and optional data revision:

```python
def load_custom(path):
    loaded = pynbody.load(path)       # bind format-specific options here
    loaded.physical_units()
    return loaded

snap = db.register(sim, simulation='simulation-A', snapshot='099',
                   revision='r1', loader='custom')
db.bind_loader('custom', load_custom)
res = cc.run(snap)
db.simulations['simulation-A'].snapshots['099']
```

Use the returned handle or `db.use()` for subsequent calculations. Registration
does not rewrite results saved earlier under a path identity. Multiple revisions
at one path require a selected handle; raw input lookup reports ambiguity.
Rebind custom loaders after reopening. Cached results remain readable without a
loader binding. Database does not recover arbitrary kwargs from an earlier
`pynbody.load()` call or serialize your loader function.

Array edits do not change the default cache key. Use `refresh` to replace the
current result, or a new data `revision` to keep input versions distinct. Moving
a default path changes identity; explicit logical identities support location
aliases. A Calculator's declared signature version must change when its scientific
behavior changes for the same parameters. Particle files are not archived.

Persistent saving requires stable file-backed input and calculator identities.
In-memory `pynbody.new()` objects, partially loaded file roots and active external
transformations cannot silently become full-file cache entries. A partial default
file load needs a distinct explicit logical identity and a custom loader that
defines how to reload it; do not reuse the full-file default identity. Put
supported transforms inside the Calculator DAG. SQLAlchemy storage is optional.
Existing databases are not migrated automatically.

After a metadata failure, keep both fields of the exception. Once the underlying
problem is fixed and the receipt exists, call
`db.recover(error.result_ref, operation_id=error.operation_id)`. This finishes
one invocation without appending another payload. With only a pinned receipt,
`db.recover(ref)` targets the original producer and leaves all reuses alone.
You can inspect an unconfirmed version with `db.fetch(ref)`. If
`publication_pending` is true, recover it and fetch it again before saving.

Use `db.bind_alias(ref, name="mass")` to name the confirmed input and recipe
without a new version. A name follows the current value after refresh. Keep the
receipt to read the original. Saving a fetched result creates a new version.
`db.describe(new_ref)["copied_from"]` reports the parent and whether the
member and frame records were copied. Only unchanged copies within the same
database can inherit those records. Keep low-level `store=` and `reuse=`
calls separate from the Database and mode arguments.

Close the connection when you finish the notebook's database operations:

```python
db.close()
```

In scripts, use `with pe.Database(...) as db:` for lifecycle management, keeping
operations that need the database inside that context.

## Local SQLite journals, checkpoints and backups

For many small transactions on a local disk, opt in to write-ahead logging (WAL).
Close other handles before switching modes. The setting persists across opens.
Omitting `journal_mode` keeps the file's policy. To switch back, explicitly open
with `journal_mode="delete"`. Database sets `synchronous=FULL` on each connection.

```python
from pynbodyext import Database

with Database("analysis.sqlite", journal_mode="wal", wal_autocheckpoint=1000) as db:
    print(db.journal_mode, db.synchronous, db.wal_autocheckpoint, db.wal_size_bytes)
    progress = db.checkpoint()
    print(progress.busy, progress.log_frames, progress.checkpointed_frames)
    snapshot = db.backup("analysis-backup.sqlite")
```

WAL allows readers to keep a snapshot while a writer commits. There is still
only one writer at a time. Use it on a local filesystem shared by processes
on the same host. Avoid network shares. For concurrent writers and checkpoints
use SQLite 3.51.3 or later, or a build with the
[WAL-reset fix](https://www.sqlite.org/wal.html#walreset), including 3.50.7 and 3.44.6.
Database warns on writable WAL opens with potentially affected versions.

`wal_autocheckpoint` is a per-connection page threshold. Omit it to keep SQLite's
default. Zero disables automatic checkpoints on these connections.
`checkpoint()` uses passive mode. Long reads can leave frames outstanding even
when `busy` is zero. Compare the two frame counts. The file may retain reusable
space after the frames are copied. `checkpoint("full")`, `"restart"` and
`"truncate"` can wait for locks. A successful truncate shrinks the WAL to zero.
Checkpointing requires a writable WAL database.

Use `backup(destination)` for an open database in either mode. Copying only the
main file can miss committed WAL pages. The online backup returns an absolute
path to a standalone DELETE-mode copy. It retains the UUID and saved results.
External particle files remain at their original paths. Use a new filename
without SQLite sidecars in an existing directory. Repeated lock contention for five
seconds raises `TimeoutError` and leaves the destination unpublished. On POSIX, publication
requires hard links. A read-only source supports inspection and backup.
Open it without journal options. SQLite may still need access to the WAL and
shared-memory files or permission to create them.

## Run the complete example

From the repository root:

```bash
uv run --no-sync python examples/save_results.py
```

The script writes and reloads a four-particle Tipsy file, checks units, saves and
refreshes results, reloads an exact selection and a halo, then reopens SQLite
with a loader that raises. Its final cache-hit assertions prove that root,
selection and halo results can be reused without loading particles. It prints
the temporary output directory and keeps the files for inspection.

## Run a fixed study

```python
from pynbodyext import Database, StudyTable
from pynbodyext.properties import ParamSum

with Database("analysis.sqlite") as db:
    snapshot = db.snapshots["snapshot_099"]
    sample = db.study(objects=[snapshot], calculations={"mass": ParamSum("mass")})
    sample.save(name="sample-v1")
    plan = sample.plan()
    attempt = sample.run(errors="collect")
    failed = attempt.cells(status="failed")
    attempt.save("sample-attempt.json")

frozen = StudyTable.load("sample-attempt.json")
row = frozen[frozen.objects[0]]
if row.cell("mass").status == "succeeded":
    print(row["mass"])

with Database("analysis.sqlite", read_only=True) as db:
    current = db.studies["sample-v1"].collect(missing="keep")
```

`run()` records the invocation. `collect()` captures the current pinned versions
and needs neither loaders nor calculator bindings. In auto mode a repeat uses
the same result versions as single-object runs. Use `mode="refresh"` to retry
a failed refresh, passing `cells=failed` to target the exact coordinates.

Reopening a definition requires its owning database. A computation on a cache
miss needs its registered calculator implementation or an exact live binding
through `bind_calculators`. Study verifies the live state of signed constructor
parameters, including normalized values, before using that signature. Bind any
custom particle loaders again after reopening.
A table file embeds values and units and can reopen with `StudyTable.load` alone.
For a successful cell, `cell.ref.record_ref` is the underlying pinned ResultStore
receipt. Pass `cell.ref` to `db.fetch` to check the database namespace as well as
the exact version.

A failed cell carries its diagnostic. An incomplete cell can carry a separate
`recovery_ref`; use `db.recover` to finish a recoverable save and collect again
to observe the cache. Portable table export rejects opaque values and requires
`overwrite=True` to replace an existing file. See [ADR-021](adr/0021-database-studies-and-detached-tables.md).

## Find the particles behind a measurement

A saved calculation records each Filter view it consumed. Open the same database later to load those particle indices in order, including duplicate indices. Start from a catalogue that declares an exact subhalo membership. When importing your own catalogue, `host.subhalos.register(7, particles=view)` binds a snapshot view to the original subhalo ID. Omit `particles` to record an object whose membership is unknown.

```python
from pynbodyext import Database
from pynbodyext.filters import Disc, FamilyFilter
from pynbodyext.properties import AngMomVec, KappaRot
from pynbodyext.transforms import AlignVec

db = Database("analysis.sqlite")
snap = db.snapshots["snapshot_099"]
host = snap.catalogues["groups"].halos[42]
sub = host.subhalos[7]
stars = sub.members.register("star")
face_on = AlignVec(AngMomVec())
disc = Disc("10 kpc", "1 kpc")
calc = KappaRot().transform(face_on).filter(disc)
result = calc.run(stars)

disk = stars.members[disc]
particles = disk.load()
origin = stars.members.where(filter=Disc, transform=face_on).one()
face_on_particles = origin.load(frame="selection")
measurements = disk.used_by
```

`members[selector]` reads previously registered membership. The strings `"star"` and `"dm"` stand for the corresponding `FamilyFilter` instances. An empty confirmed member has a particle count of zero. A missing registration raises `KeyError`. When several origins selected the same sequence, `.load()` still works and `.origins` lists them. If the particle sequences differ, choose an origin with `.where(...).one()`.

Selection-frame loading replays witnessed rotations, position shifts and velocity shifts on an independent view. A periodic wrap or an unreported custom transformation can leave the recorded frame incomplete. Its origin still provides the original-coordinate particles. Both forms of loading require access to the recorded snapshot revision.

## Find outputs and compare subhalos with hosts

`results.where` returns metadata for saved outputs. A Filter class matches a type, and a Filter instance matches its full signature. `transform=` matches an ordered method or chain. `uses=` also searches dependencies used for tasks such as measuring an axis. `context=` matches the actual recorded frame. Predicates in a single query apply to one output.

```python
hits = stars.results.where(transform=face_on, filter=Disc)
hit = hits.one()
value = db.fetch(hit.ref).value
uses = hit.members.where(role="output_filter", filter=disc)
original_particles = uses.one().load()
```

A standalone result has output path `()`. A named Pipeline emits one hit per leaf, with paths such as `("kinematics", "krot")`. These paths share the pinned root receipt. To trace an earlier Study value after a refresh, pass its cell's `ref` and the desired `output` path to `db.results.where`.

Missing member observations give `hit.members.recorded == False`. If the recipe
index lacks a declared output for a confirmed result, `db.results.where` raises
`ValueError`. You can still [fetch the pinned value](../tests/test_database_result_queries.py)
directly with `db.fetch(ref)` if its payload is intact.

Use the catalogue inventory as the left table when the sample denominator includes subhalos with missing measurements. Object and host locators include the database, snapshot and catalogue revision, and preserve the original number's type. `to_dataframe(limit=100, offset=0)` reads a page in catalogue row order. Metadata browsing leaves the particle loader idle.

```python
from pynbodyext.properties import ParamSum

cat = snap.catalogues["groups"]
mass = ParamSum("mass")
sub_measure = mass.filter(FamilyFilter("star"))
inventory = cat.subhalos.to_dataframe()
child = db.results.where(objects=cat.subhalos, calculator=sub_measure).to_dataframe()
hosts = db.results.where(objects=cat.halos, calculator=mass).to_dataframe()
comparison = inventory.merge(
    child[["object_locator", "ref"]], on="object_locator", how="left", validate="one_to_one"
)
host_mass = hosts[["object_locator", "ref"]].rename(
    columns={"object_locator": "host_locator", "ref": "host_mass_ref"}
)
comparison = comparison.merge(host_mass, on="host_locator", how="left", validate="many_to_one")
```

A zero-mass measurement has a valid receipt. A missing measurement leaves its receipt column empty. `membership_known` describes the available particle binding independently of either result. Fixed Study tables can reopen and display their captured values after the database closes.

For host and subhalo measurements that must share one read time, put their exact handles and both calculations in one Study and call `collect(missing="keep")`. Each successful cell then retains its version even if another writer refreshes the database.

## Compare particle membership

For the registered subhalo and its host above, compare the saved indices without loading either snapshot.

```python
overlap = sub.overlap(host)
print(overlap.intersection_count, overlap.left_fraction, overlap.right_fraction)
print(overlap.is_subset, overlap.same_sequence)
db.close()
```

The fractions use distinct particles in the subhalo and host respectively. An empty denominator gives `None`. Only `same_sequence` checks order and duplicates. Both handles must share an open database and the same root snapshot revision. An object without known membership cannot be compared. A catalogue host link alone does not establish containment.

## Trace a galaxy with SubLink

Supply the single HDF5 file containing the galaxy, or a column mapping from `illustris_python.sublink.loadTree`. This example uses SubfindID 7 at snapshot 99. Choose the file and ID for your own galaxy.

```python
from pynbodyext.sublink import SubLinkTree

path = "tree_extended.0.hdf5"
key = (99, 7)
tree = SubLinkTree.read(path, root=key)
print([node.key for node in tree.main_branch(key)])
for descendant in tree.mergers(key):
    print(descendant.key, [p.key for p in tree.progenitors(descendant.key)])
```

The branch includes the starting node and follows `FirstProgenitorID` even across skipped snapshots. A merger here is a main-branch descendant with multiple direct progenitors, with no mass-ratio cut. `tree.ancestors(key)` visits all earlier branches. `tree.descendant(key)` returns `None` at a terminal node. Following a known link outside a cutout raises `KeyError`. Use the complete subtree to count mergers. A main-branch cutout can omit secondary progenitors.

To keep a version, import it once. If you have registered catalogues, bind the exact revisions for the corresponding snapshots. The example assumes the earlier subhalo has one saved total mass.

```python
from pynbodyext.properties import ParamSum

with pe.Database("analysis.sqlite") as db:
    cats = {s: db.snapshots[str(s)].catalogues["groups"] for s in (99, 97)}
    db.import_sublink(path, name="galaxy", revision="v1", root=key, catalogues=cats)

with pe.Database("analysis.sqlite", read_only=True) as db:
    tree = db.tree("galaxy", revision="v1")
    previous = tree.object((97, 8))
    print(tree.locate(previous).key)
    hit = previous.results.where(calculator=ParamSum("mass").signature_key).one()
    print(db.fetch(hit.ref).value)
```

`tree.root_key` preserves the selected coordinates and is `None` for an unfiltered import. Omit `catalogues` for topology alone. Unbound snapshots and absent subhalos raise `KeyError` on object lookup. Reopening reads the stored links without accessing the HDF5 file or particles. Tree pointers use `SubhaloID`. The catalogue number must be the integer `SubfindID` for that snapshot.

For large files, pass `root`. With `LastProgenitorID` the reader scans two ID columns in blocks, then slices the subtree. Without it, the reader indexes the supplied topology before selecting ancestors. Reopening holds the selected version in memory. Particle arrays and physical catalogue fields are excluded. See [ADR-026](adr/0026-particle-overlap-and-sublink.md).

## Measure a main branch

Run `uv run --no-sync python examples/follow_branch.py` from a full workspace for a self-contained example. The code below uses the imported tree from the preceding section. Omit `root` to start at the explicitly imported root. An unfiltered forest requires a starting key.

```python
import pynbodyext as pe
from pynbodyext.properties import ParamSum

with pe.Database("analysis.sqlite") as db:
    tree = db.tree("galaxy", revision="v1")
    study = tree.study(root=(99, 7), calculations={"M": ParamSum("mass")})
    study.save(name="mass-history")
    table = study.run(errors="collect")
    table.save("mass-history.json")

history = pe.StudyTable.load("mass-history.json").timeline
print(history.snap_nums, history.subfind_ids)
print(history.column("M", units="Msol"))
print(history.cell((97, 8), "M").status)
```

The axis runs from the selected node to earlier snapshots in SubLink order. Snapshot numbers are identifiers. A physical time axis needs the simulation's own time or redshift metadata. The time series contains one point per actual node, even if a catalogue is missing. The normal Study table and `plan()` contain only exact inputs.

| At a node | `timeline.cell(key, "M")` |
| --- | --- |
| No catalogue bound for its snapshot | `missing` with reason `unbound_catalogue` |
| No subhalo with that integer ID | `missing` with reason `unregistered_subhalo` |
| Subhalo exists without known particles | `missing` with reason `unknown_membership` |
| Excluded by a table filter | `missing` with reason `filtered_out` |
| Exact input | Original Study cell, including status, pinned reference and any error |

`timeline.column` masks gaps and unsuccessful cells. A measured zero stays zero. Use `study.collect(missing="keep")` to read existing measurements without execution. With the database open, `db.studies["mass-history"]` returns the original frozen coverage. After adding new registrations, call `tree.study` again and choose a new name to save the expanded definition. Ordinary studies have `timeline is None`.

## Compare two histories by redshift

Load two exported branch tables. Each simulation supplies its own mapping from
snapshot number to redshift, including snapshots with missing measurements.
Replace the illustrative maps below with the metadata for your runs.

```python
from pynbodyext import StudyTable

a = StudyTable.load("history-A.json")
b = StudyTable.load("history-B.json")
paired = a.align_redshift(
    b, redshifts={99: 0, 98: 0.04, 96: 0.5},
    other_redshifts={80: 0, 77: 0.2, 75: 0.4}, max_delta_z=0.05,
)
mass_a, mass_b = paired.columns("M", units="Msol")
for match, (left, right) in zip(paired.matches, paired.cells("M"), strict=True):
    print(match.left, match.right, match.left_z, match.right_z, match.delta_z, right.reason)
```

The comparison keeps every point in A in branch order. Both 99 and 98 select
80 in B. The candidate for 96 is 75 with `delta_z = right_z - left_z = -0.1`.
This exceeds the absolute tolerance, so `matched` is false. The right cell
has reason `outside_tolerance` and its column value is masked. The candidate's
coordinates remain available. Omit the tolerance for unrestricted nearest
matches, or use zero for exact redshifts.

Each redshift must be finite and greater than −1. Search only recorded points.
Equal distances favour the first point on B's timeline. Matching uses the
coordinates even if a measurement is missing. Accepted pairs retain each
table's own status, errors and pinned receipts. Use `paired.columns("M", "mass", units="Msol")`
for different labels. Check that your columns describe comparable observables.

### Draw a merger tree

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

layout = layout_merger_tree(tree, root=(99, 7))
ax = plot_merger_tree(tree, root=(99, 7), labels=True)
ax.figure.savefig("mergers.png")
```

Pass a SubLinkTree or a stored tree. A stored root can be used by omitting
`root`. Each leaf gets one column. The vertical coordinate is the actual
snapshot number, and dashed edges span skipped snapshots. Markers label
SubfindID when requested. A required progenitor outside a cutout raises
`KeyError`. The [runnable example](../examples/compare_galaxies.py) creates two trees
and compares them after closing both databases.

## Process a large catalogue in batches

Use the open `db` and a catalogue `cat` with known subhalo membership. Each column accepts a calculator, a full signature or a readable key.

```python
columns = {"M": ParamSum("mass").signature_key}
with db.particle_cache() as cache:
    for group in db.study_batches(objects=cat.subhalos, calculations=columns, batch_size=32, max_particles=500_000):
        page = group.run(errors="collect")
        print(page.column("M", units="Msol"))
    print(cache.hits, cache.misses)
```

Pass the catalogue collection directly for keyset pagination. An iterable of exact handles or references also works. The first iteration freezes the columns. Each batch is an independent Study. Duplicate exact inputs within a batch raise an error. No global de-duplication or cross-page snapshot is assumed. New registrations may appear on later pages. Save each batch separately or consume it before moving on. For a generic catalogue, unknown membership requires registration or prior sample selection. The branch-specific gap policy applies only to trees.

Omit `max_particles` to batch by row count alone. A positive particle budget
also bounds the sum of registered selection lengths, counting repeated indices
and whole snapshots at full size. A single larger object occupies its own batch.
The planner keeps input order, may look ahead one object, and reads membership
metadata without loading particles. This budget estimates work. A loader can
still allocate a full snapshot.

### Reuse one snapshot across batches

Use the optional `with db.particle_cache()` around serial work on the same snapshot. It applies to database handles, including `.load()`, calculator runs and Study cells. Without the block each particle request calls its loader as usual. Already loaded simulations passed directly to calculators bypass it.

- `cache.hits` counts root reuses. `cache.misses` counts loader attempts, including failed ones. Planning, collecting and result hits use neither. A warm result cache can therefore give two zeros.
- `mode="refresh"` recomputes the result and can reuse particles. Call `cache.clear()` to release the root and force a fresh load on the next particle request. Counts are cumulative. A change of snapshot, revision, replica or bound loader replaces the entry. Use a new revision for changed scientific data.
- Each nested block has its own entry. Exit releases the cache's references even on error. A view you still hold can keep its source alive. Use serial calls with fixed inputs and loader settings.

Pynbody copies accessed fields into independent working arrays before they can be modified. A copy can span **the entire root field**, even for a tiny subhalo. Batch size limits the number of results held together. It does not cap the memory needed for a snapshot. Leave caching off for a loader that needs per-call side effects or calculators that depend on custom snapshot methods. The [runnable example](../examples/follow_branch.py) checks the number of loads using two one-object pages.

### Read a family-specific field from a Gadget snapshot

For mixed snapshots, `ParamSum("u").filter(FamilyFilter("gas"))` reads the same family field as `snap.load().gas["u"]`. A standalone family filter and intersections that constrain a single family keep native field lookup. Both sides of an intersection still evaluate on the parent view. Plain masks, negations and unions make no family guarantee. Particle caching does not change these rules.

A family view uses the current in-memory snapshot. On a mixed Gadget snapshot, evaluating `sim["rho"]` first can create a global SPH estimate that shadows the stored gas density even in `sim.gas["rho"]`. If the root holds both arrays, reading that field through `FamilyFilter` raises `ValueError` and prevents the failed result from being stored. Other fields remain available. A custom loader must supply a clean root. The same check covers its source when using the particle cache. To compare both densities, run the two measurements separately against the database handle, each with `mode="manual"`. This gives each calculation a fresh working view, including inside `db.particle_cache()`. Avoid combining these two lookups on the same live snapshot or in one Pipeline. Use `mode="refresh"` on the separate gas calculation to save a new version.

[FamilyFilter version 1](adr/0030-filter-family-views.md) changes the signature of recipes that use it. Rerun affected calculations with the current recipe. `db.fetch(ref)` reads the saved value from an old receipt. You may see a version warning when the calculator description is rebuilt. `CalculatorBase.from_key(old_key)` rejects a version mismatch. Build the current recipe to run it again. Existing aliases and saved Study names retain their old bindings. Use new names for the revised definitions. Check old gas density results before comparing them with the stored Gadget field.
