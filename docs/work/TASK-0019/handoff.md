## 2026-12-24 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-24 — Scientific source layout on Windows

- Baseline — `d43a4b8`, Python 3.11.15, uv-managed environment, the same native extension and data inputs on both sides. Local comparison files live under the ignored `.cache/TASK-0019*` directories. No generated benchmark outputs belong in Git.
- P0 — recorded [ADR-061](../../adr/0061-scientific-source-layout.md). The initial architecture tests exposed four failures involving validation through column density, catalogue dependencies in tracking, gas-specific projection geometry and missing bin owners. The nine historical measurement keys already worked.
- P1 and P2 — shared array helpers, neighbourhood geometry and projection geometry now have direct callers. Four private SPH modules and eight measurement kernels moved under their owners. Preserve bin registration and record locations. The focused suites passed 231 and 647 tests respectively.
- P3 — moved 54 measurement modules to seven domains. Old names and new imports point to the same module. Keep 54 forwarding stubs for static imports. Additional red cases caught legacy function pickle references, duplicate registrations on reload, unresolved discovery routes and missing types for direct imports.
- P4 — grouped interactive controllers and moved block serialization into the product layer. The first boundary and coverage checks exposed seven failures. A fresh process also exposed the missing `viz._recording` pickle path. Retain the lazy reader. The 182 focused tests passed. Eight synthetic and two real-snapshot HDF5 pairs were byte-identical, including DTFE and natural-neighbour grids from 512 gas cells of `cosmobox_015.hdf5`.
- P5 — directed imports from both live and saved results, the domain graph, historical imports, reloading, pickle references, examples and bilingual source links have regression coverage. A final red test found that sightline integration still obtained the nuclei kernel via the column calculator. It now imports the same function directly. All 319 focused cases passed. There are no eager import cycles and the three previous deferred components remain.

### Comparison evidence

- Imported the old checkout and current source in separate processes. Checked 282 previous public module paths, 137 ordered export lists, 1,879 object routes, 1,824 callable routes (1,782 inspectable signatures and 42 annotation fallbacks), 4,542 methods, 570 aliases, 29 recipe round trips, 12 catalogue and history outputs, nine record codecs and both startup and populated registries. No existing route differed. New implementation paths are additive. All 4,593 original disclosure nodes still resolve.
- Ran `benchmarks/compare/{particle_kernels,projections,deposition_and_groups}.py` with `--repeats 1 --save` before the moves and `--compare` plus a second `--save` afterwards. Compared field names, shapes, dtypes and raw bytes, excluding timings and allocation counters. All 189 outputs, including 79 unit fields, matched. This covers the exercised snapshots and synthetic cases.
- Built the core source distribution and native wheel in a clean copy, plus the metadata-only full wheel. Checked the artifact pair, the 357 Python sources, 54 stubs and isolated imports. Mypy resolved 172 old and new declarations identically with and without the plugin via PEP 561. Rebuilt after updating the C++ guide link and catalogue. All 412 source, stub and catalogue files in both the final wheel and source distribution matched the working tree byte for byte. The fresh installation passed legacy imports, pickle, native smoke, recipes, annotations, discovery and reload checks.

### Repository checks

- Ran the Makefile targets through `uv run --no-sync python` on Windows. Distribution versions, `uv lock --check`, Ruff, mypy with the plugin (412 files), the direct typing fixture without it, docs and `scripts/refresh_disclosure.py --check` passed.
- The first concurrent runs saw two obsolete dependency assertions and one stale guide link during edits. The assertions described the old indirect import of the nuclei kernel. Reproduced it separately before changing that import, checked the new direct dependency, regenerated the catalogue and restarted both suites on fixed sources.
- Final Windows runs with SQLite and disposable loopback PostgreSQL 16.2 passed. Fast pytest (`-m "not data and not slow"`) passed 6,980 cases with 71 deselected. Unfiltered pytest passed all 7,051. Both runs emitted 13 warnings involving the SQLite 3.50.4 WAL advisory, an empty selection and a deprecated upstream angular momentum option. Linux and macOS were not tested.

### Review

- Local branch `codex/science-package-layout`. Commits `e5c15db`, `a500b9a` and `8f36390` cover the baseline, shared kernels and source moves. Check [ADR-061](../../adr/0061-scientific-source-layout.md) against the calculator and import boundaries before merging.
- Pending authorization to publish the issue and pull request. The local implementation and checks are complete. Link the issue in metadata and move to review when the PR is open.

## 2026-12-24 — Review

- The maintainer authorized publication and integration after passing checks. [Issue #135](https://github.com/wx-ys/pynbody-extras/issues/135) and [PR #136](https://github.com/wx-ys/pynbody-extras/pull/136) track the work. The base is `d43a4b8`.
- A second inspection verified the import graph, historical discovery aliases, isolated distribution contents and the absence of changes on previously tested public routes. The compatibility boundary for filesystem discovery and explicit reload is documented in ADR-061.

## 2026-12-24 — Integration record for PR #136

- This completion record takes effect when PR #136 merges. The release decision covers the measured API and numerical parity above. Preserve the links to issue #135 and the PR in both work item languages.
- Require a successful `compatibility.yml` run on the exact PR head before merging. The GitHub run records the Linux, macOS, Windows and PostgreSQL results. The optional SQLite comparison inputs are outside the scope of the layout change.
