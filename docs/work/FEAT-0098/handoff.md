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
