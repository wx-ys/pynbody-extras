## 2026-12-30 — Codex

- State: in-progress
- Done: reserved FEAT-0098 from main dcd09fde. Reviewed ADR-038 and ADR-075,
  solver and measurement ownership, source layout and existing regression tests.
- Next: extend the shared target metadata to potentials and establish both references.
- Commands: git fetch origin main, git worktree add, uv sync --locked --all-packages --all-extras,
  python scripts/locate.py Gravity, python scripts/new_work_item.py.
- Failing test: new functionality has no baseline implementation.
- Blockers: human review of native architecture required for acceptance.
- Files: docs/work/FEAT-0098, docs/adr/0085-gravity-solvers.md and Chinese pair.
- Env: Windows, CPython 3.11, MSVC.

## 2026-12-30 — Codex, common queries

- State: in-progress
- Done: matched rows, length floors and nearest-image potential share the
  force path. Added prepared fields, optional analytic acceleration gradients
  and one snapshot adapter. The tree currently evaluates requested tides
  by direct pairs and reports this cost.
- Next: Ewald reference and periodic gauge.
- Commands: 243 baseline and 258 updated focused tests passed. MSVC
  standalone core passed after recompiling all changed headers. Gravity
  lint and type checks passed.
- Failing test: the baseline rejected source_indices for potentials and
  box_size in the snapshot adapter. The first catalogue run needed examples
  for the two new records. A stale development object gave a linker error.
- Blockers: native review pending.
- Files: cpp/gravity, cpp/bindings/module.cpp, pynbodyext/gravity, tests/test_gravity_field.py.
- Env: CPython 3.11, MSVC OpenMP. A NumPy prototype for 100,000 uniform
  sources and 64³ cells took 0.60 s for TSC versus 0.04 s for a real FFT
  and four inverse transforms. Periodic neighbour lists plus a scalar
  short-potential loop for 10,000 targets took 3.43 s. A 512-particle
  27-image vectorised real sum took 1.60 s. These single-run profiling
  observations select native loops, without serving as speedup claims.
