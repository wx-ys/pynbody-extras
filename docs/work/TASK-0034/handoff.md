## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Codex, isolated integration worktree

- State: in progress
- Merged the published gas, torque and halo heads `a7e1d19`, `170b382` and `24313be` in a worktree based on `cbdf58f`. Kept every public route. Rebuilt the native extension and regenerated the index, inventory, registry, audit reports and discovery catalogue from the combined source.
- Both two-output position-only cases first failed at `t.velocity[i, mask]` with `TypeError`. A truncated velocity array and an integer presence mask reached invalid indexing. Validate required fields at the shared trajectory entry. Omission now raises `ValueError`, while a measured zero and a second nonzero speed give the expected change of 24 Msol kpc km/s in the z component.
- Moved the new cases into `tests/test_particle_history_integration.py`, leaving the original budget tests intact. All six integration cases passed. A replayed eleven-output pipeline recovers a first apocentre of 12 kpc at 7.25 Gyr, the expected torque sign, identical angular momenta from both sources and hydrogen conservation.
- Checked 271 property exports against their owning modules. The shared `field` method is recorded once under its defining base. Both existing fully qualified `GasSpecies.field` lookups resolve to that method.
- Commands: `uv sync --frozen --all-packages --all-extras --reinstall-package pynbodyext-core`, `uv run --no-sync python scripts/refresh_disclosure.py`, `uv run --no-sync python -m pytest tests/test_particle_history_integration.py tests/test_angular_momentum_budget.py`.
- Next: verify any updated feature heads, repeat the full suite on the combined tree and check the integration PR.
