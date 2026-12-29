## 2026-12-30 — Codex

- State: in-progress
- Done: created a separate branch from dcd09fde and reviewed PR #164, ADR-073, the field, gravity, orbit and stellar consumers, tests and timing code.
- Next: reproduce the missing adaptive behavior and establish numerical and timing controls.
- Commands: uv sync --locked --all-packages --all-extras and python scripts/locate.py PotentialExpansion.
- Failing test: locate.py AdaptivePotential found no source.
- Blockers: none
- Files: both specifications and meta.json
- Env: managed Python 3.11 on Windows.
