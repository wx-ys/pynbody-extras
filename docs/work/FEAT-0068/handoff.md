## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — ADR-056 implementation for PR #119

The maintainer accepted the decision including the calculator and import
changes, and allowed incompatible implementation paths during development.
The [migration notes](en.md) list the visible changes. Work remains in review
until merge. No dependency, native ABI, data format or stored result changed.

### Review by responsibility

- `1ff5ab9` is the pre-migration reference. `28b1a9a` records approval.
  Numerical definitions and their direct consumers moved together in `1218bc4`
  so that imports of moved modules and the image readiness callback stayed valid.
- `6413bd5` extracts the calculator-free Matplotlib panel package. `e64ef36`
  switches `viz` to deferred presentation imports and attaches registered
  observations. The independent pixel change is `78288ea`.
- `3efe161` fixes repeat conversion when a shared unit depends on scale factor
  or Hubble parameter. `66c3499` adds the [synthetic example](../../../examples/imaging_panels.py).
  `7aa71e4` exercises all three imaging routes in a fresh process.

### Reproduction and parity

1. Before switching, archived the Python tree at `1ff5ab9` and captured nine
   recipe payloads and full hashes, an inline observation, a forced-external
   HDF5 observation, discovery metadata, public names, extents and import
   graphs in an ignored local cache. For the recipes use x, y, z bins from
   zero to 4, 3, 2 with unit spacing. Use an orthographic +z camera at
   (2, 1.5, 1), width (4, 3), depth 2 and resolution (4, 3). Compare the
   2-D mass sum image, 3-D mass density volume and projection, scalar integral
   with steelblue transfer, its column and R band, and a rho Voronoi
   measurement, projection and observation. All nine payloads and hashes
   matched. All keys reconstructed. Discovery and package exports matched.
   Both pre-move observations reopened with exact types, columns and RGB.
2. Executed the [three-method comparison](../SPIKE-0007/en.md) and both
   language versions of the [panel guide](../../observation_panels.md) with
   Agg. Checked the generated two-epoch comparison and zoom figures visually.
3. Compared the baseline and new Python owners with the same native extension
   and `testdata/arepo/agora_100.hdf5` in physical units. The centre was the
   gas potential minimum among 119,065 cells. Used all sites, normal (6, 9.2,
   15), width (10, 6) kpc, depth 36 kpc and resolution (15, 9) for the
   Voronoi rho integral. For the particle maps centred the in-memory positions,
   binned x and y over the same widths and counts, and compared
   `mass.sum.density` and `sph_render(wrap=False)["mass.density"]`.
   All three (9, 15) arrays were elementwise identical to their own baseline.
   For the Voronoi subview (−3, 1, −1, 1) kpc at (30, 15), the 18 coincident
   column samples matched the parent with relative tolerance 1e−10.

### Failure evidence

- Before the move the missing numerical package, panel entry point,
  `scale_groups`, `subview` and `inset` failed focused tests. Cold `viz`
  loaded Matplotlib. The standalone raster and panel bounds differed by 0.5.
  The package contract then caught the new layer and changed cycle list.
  It now enumerates the actual directed edges and allows only
  `imaging._display` to import `plot._adapters` on explicit display requests.
- The cross-epoch redraw test reproduced 24 kpc for a 6 kpc value. Binding
  only the value unit to the reference epoch restored 6 kpc without changing
  detector metadata. Panel and observation tests passed.
- Two guide checks initially failed while the Chinese reference page was
  missing. Both passed after the translation was in place. The first full
  run had 5,555 passes and one packaging failure. Setuptools interpreted the
  sandbox temporary path's braced identifier as a configuration variable.
  Retried in the standard Windows temporary directory without changing the test.

### Final checks on Windows

From the repository root using the uv environment and Matplotlib Agg, the
Makefile equivalents for version synchronization, `uv lock --check`, Ruff,
both mypy runs, `scripts/render_index.py` and `scripts/check_docs.py` passed.
Checked changed Markdown links locally. `git diff --check` passed.

- `uv run --no-sync python -m pytest -q -m "not data and not slow"` passed
  5,487 tests with 70 deselected.
- `uv run --no-sync python -m pytest -q --tb=short` passed all 5,557 tests,
  including the two distribution rebuilds. The 12 warnings concern SQLite
  WAL and an empty snapshot. No live PostgreSQL or cross-platform run was
  performed locally.
- A separate 93-test run covered the extended three-method cold import,
  both image import orders, typed volume replay, layers, panels and package
  guides. It passed after the last test expansion.
- `uv run --no-sync python examples/imaging_panels.py --output-dir .cache/adr056/plots`
  produced `epochs.png` and `zoom.png`. Generated arrays, HDF5 files and figures
  are ignored. Only the example and its documentation are tracked.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #119](https://github.com/wx-ys/pynbody-extras/pull/119) merged on 2026-12-23 at [`bdb3692`](https://github.com/wx-ys/pynbody-extras/commit/bdb3692519b268b02bdc587c4007dc6a80d60cb2).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
