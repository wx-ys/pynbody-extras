## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 — Codex on Windows

- State: review
- Base: [#111](https://github.com/wx-ys/pynbody-extras/pull/111) merged at `32fadd6`. The tree matches `b21d4b5`. Follow-up [#112](https://github.com/wx-ys/pynbody-extras/issues/112) tracks this review.
- Decision: Keep public class paths, the evaluation engine, persistence formats and optional integrations. Share the private operations identified in the [specification](en.md). Human review covers calculator and import boundaries.
- Environment: Windows, uv-managed CPython 3.11, local testdata, SQLite 3.50.4, loopback PostgreSQL 16.2 in a temporary directory, two OpenMP threads and Agg. No dependency changes.
- Next: Review the five implementation commits below. Verify Linux and macOS separately. No local blockers.

### Regressions and fixes

| Commit | Observed before the fix | Verification |
| --- | --- | --- |
| `e52fe40` | Empty observation indexes read the wrong field. Two deep graph traversals recursed past the interpreter limit. Performance rows counted shared nodes as hidden. Labels resolved the declaration five or eight times. | Ten result cases cover those failures, live local declarations, introspection, copied graph ownership and bounded cycle handling. Live labels need no path resolution. A stored label resolves the class at most once. |
| `84536e1` | Measurements imported unrelated calculators for column handling, counted populations twice and allocated dummy masks. The star-forming sequence assigned bins twice. | Seven catalogue tests and 320 seeded comparisons of sampling, conditional percentiles, mass functions and the star-forming sequence. All compared fields matched. |
| `dc6d826` | Six study and three ORM checks detected redundant work. | In the test fixture each column went from four decodes to one for planning, four to two for collection and five to two for an empty run. Independent table verification is retained. Label lookup decodes no signatures. |
| `430193f` | After an interrupted save, counts and previews exposed versions absent from discovery and lookup. This also affected signed-zero halo addresses. | Replayed manual publication, reuse, refresh and recovery. With 25 pointers and one pending receipt, the preview still shows 20 of the 24 visible entries. Counting works with a single SQLite bind. Reads exclude result payloads. |
| `432912a` | Eight cases exposed inconsistent band selection, duplicated observation assembly or invalid batch sizes. | Compared live and planned bands, named-map precedence, unknown keys, mixed camera units, detector axes and regular, leaf and tiled results. |

### Compatibility and checks

- Scanned 311 package Python files. `python tests/import_graph.py --eager --cycles` returned an empty list. `python tests/import_graph.py --cycles` dropped from five groups to three. Removed exactly the obsolete edges from the contract.
- Compared fresh interpreters using a `git archive` of the baseline and the working tree with the same native extension. Imported 308 shared modules (excluding the mypy plugin), compared 135 ordered export lists and 2,375 same-path module-defined public callables. Names, parameter kinds, simple defaults and default object types matched. This does not compare every annotation or arbitrary object value.
- Fourteen stable recipes matched on full JSON, hash, pretty form, constructor arguments, parameter rows and repr. Examples in both calculation guides executed on a synthetic snapshot. Reviewed 41 production Python files changed, with a net reduction of 66 lines.
- Used `uv run --no-sync python` for the Makefile equivalents. Distribution sync check, `uv lock --check`, Ruff lint, both mypy modes, index generation and documentation checks passed. The initial fast run passed 5,302 tests with 70 deselected. The first dual-backend run passed 5,396. Added three copy, cycle and local-class tests, and tightened the SQL bind test. Then rechecked 187 targeted tests and 48 documentation and layer tests. Existing format-only differences outside the edited sections were left alone.
- Final run with `PYNBODYEXT_TEST_POSTGRESQL_URL` set and `uv run --no-sync python -m pytest -q --tb=short -rs --durations=8` passed 5,399 tests in 362.12 seconds. No skips. Eleven warnings concerned the existing SQLite WAL version check. One warned about an empty ParamSum selection. Both test servers stopped and their temporary directories were released.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #113](https://github.com/wx-ys/pynbody-extras/pull/113) merged on 2026-12-23 at [`eeecbcc`](https://github.com/wx-ys/pynbody-extras/commit/eeecbcc5160e1b2dc1bac75ff3e20a5c04a420f2).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
