## 2026-12-12 — Windows, CPython 3.11.15

- User selected SubLink after the question about time ordering. See ADR-026 for semantics. Status is review pending human review of the core addition.
- Initial traversal and persistence tests failed with missing APIs. The next four failures covered main-branch merger queries and sibling validation. A clipped main-branch mapping also failed when it retained the source LastProgenitorID.
- `python -m pytest -q tests/test_sublink_io.py tests/test_sublink.py tests/test_database_trees.py` passed 32 tests with synthetic SubLink columns and HDF5, including a SQLite reopen without the HDF5 file.
- HDF5 is a direct dependency using the already locked h5py version. The core reader, topology index and optional database binding live in core/_sublink_io.py, core/sublink.py and database/trees.py. Imports batch rows and share the validated topology with the returned view.
- Next verification is a real TNG cutout with an independently known merger history. No project data or test assets are committed.

## 2026-12-12 — Scale and reproducibility checks

- The import now records the selected SubhaloID, deriving `root_key` from the original node. Two tests failed before this metadata existed. The 32 topology, file and database tests passed after the change.
- Ran both guides' identical example blocks against temporary subhalo catalogues, a synthetic HDF5 file and a saved mass measurement. The reopened query returned the original value.
- A local synthetic forest of 500 branches × 100 snapshots took 0.008 s to select and store one branch, 0.630 s to import all 50,000 nodes and 0.517 s to reopen the full version on Windows. These timings illustrate the in-memory, single-file case only. A simulated failure while inserting the second batch rolled back the entire version. Retrying the same revision succeeded.
- The original SubLink file is only needed for import. Use a real TNG cutout for scientific validation before interpreting the output.

## 2026-12-12 — Installed core and final Windows rerun

- A clean non-editable `uv sync --frozen --package pynbodyext-core --no-default-groups --no-editable` ran in a temporary environment using cached packages. In isolated Python with UTF-8 enabled, no SQLAlchemy was present. The installed core passed the native probe, a SubLink merger and main branch query, and a round-trip of a sphere-filtered mass calculator.
- The final fast suite passed 2,071 tests with seven optional pandas skips. Both non-data slow tests passed. The six external-data tests still need the OSF files. The full run exited during download. Ruff, mypy on 150 modules, distribution version checks, `uv lock --check` with the configured index and the bilingual docs check all passed.

## 2026-12-13 · Integration check

- State: done
- Done: [PR #61](https://github.com/wx-ys/pynbody-extras/pull/61) merged. Read-only queries recovered the branch and a pinned result after removal of the source. [TASK-0006](../TASK-0006/en.md) covers the separate check against real TNG data.
- Verification: [Windows, Ubuntu and macOS](https://github.com/wx-ys/pynbody-extras/actions/runs/48963728298) passed after merge. [TASK-0004](../TASK-0004/handoff.md) records the later 2,195-test Windows run with pandas and both OSF datasets.
- Next: Keep this record through the retention window.
