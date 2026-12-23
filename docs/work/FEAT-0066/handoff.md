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
