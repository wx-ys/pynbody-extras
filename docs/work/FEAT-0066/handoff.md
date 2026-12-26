## 2026-12-23 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-23 15:39 +08:00 — Codex @ Windows

- State: review
- Done: P0–P4, ADR-055, five bilingual guide pairs, examples and two benchmarks. Preserved scalar v1 and full scientific measurements. Isolated one existing registry fixture after reproducing a test-order failure without changing any assertion.
- Next: Review the vector, SPH, UI and optional dependency boundaries in ADR-055. Cross-platform CI is manual. Other GPUs and a live PostgreSQL server remain untested.
- Commands: Ran the Windows equivalents of make check and make test-all in the uv-managed environment. Version sync, offline lock validation, Ruff, both mypy commands and docs checks passed. The fast run passed 5,425 tests before two more regression cases. Final pytest passed 5,497 tests in 298.70 s with 12 SQLite WAL and empty-snapshot warnings. Executed the five pairs of guide examples, sdist checks, a hidden TkAgg timer, the AREPO comparison and both benchmarks.
- Failing test: Before implementation, vector views, viewer, index, effects and gpu metadata were missing. The SPH test recorded 32 builds for four slabs. Later tests reproduced writable preview data, zero-depth focus, underflowed path weights, Matplotlib key collisions and a lost GPU kernel at 10⁻⁸ kpc. The first full run flagged the work index. All now pass.
- Blockers: No local failures. Human architecture review is required before merge.
- Files: See en.md and zh-CN.md for links and measured outcomes. Main entry points are pynbodyext/viz, calculate/bins, plot/volume and examples/viz_explore.py.
- Env: Windows, Python 3.11.15, uv 0.13.9, pynbody 2.8.0, NumPy 2.3.5, Matplotlib 3.10.7, wgpu 0.31.1, Intel Iris Xe Vulkan.

## 2026-12-23 15:49 +08:00 — Codex @ Windows

- State: review
- Done: Reproduced the reported explorer startup failure with cp936 and no PYTHONUTF8. The standalone command now detects a non-UTF-8 default before importing pynbody and runs the same interpreter with -X utf8 once. It forwards arguments and the exit status. Only the example entry point changes.
- Next: Review in PR #115. Other scripts on legacy code pages still need the documented Python UTF-8 setting.
- Commands: Ran uv run --no-sync python examples/viz_explore.py with Agg, verified export and replay with Chinese filenames containing spaces and compared both PNGs byte for byte with the prior UTF-8 baseline. A separate hidden TkAgg run verified linked zoom and idle refinement from 48 × 48 to 201 × 201. The focused explorer, interaction and package guide tests passed all 30 cases. Ruff, both mypy checks, package version, lock and documentation checks passed.
- Failing test: test_explorer_script_starts_without_utf8_environment raised UnicodeDecodeError on byte 0xa4 in pynbody's default_config.ini before the fix. The same subprocess now writes the image and JSON and returns argparse status 2 for an invalid resolution.
- Blockers: None for the reported command. ADR-055 remains under review.
- Files: examples/viz_explore.py, tests/test_viz_explore.py, docs/interactive_observations*.md and FEAT-0066.
- Env: Windows cp936, uv 0.13.9, CPython 3.11.15, pynbody 2.8.0.

## 2026-12-26 · Integration check

- State: done
- Done: [PR #115](https://github.com/wx-ys/pynbody-extras/pull/115) merged on 2026-12-23 at [`2c263a2`](https://github.com/wx-ys/pynbody-extras/commit/2c263a221de4a55ae82b9d335b95b627ae33304b).
- Verification: Checked the merge against the paired acceptance record and the evidence above.
