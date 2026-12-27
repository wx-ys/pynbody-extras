## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 — Implementation and scientific review

- Started from `8eea79f` on a dedicated worktree for issue #166. Read the
  published equations and method comparisons recorded in ADR-076. Developed
  the implementation independently. No additional runtime dependency.
- First failure evidence came from the absent `density_steepening` profile
  method and the missing `splashback_events` import. The velocity and
  directional controls exposed missing frame and support parameters.
  Three position-only tests initially failed on `include_velocity`.
- Added a spherical profile Post and detached history functions, preserving
  query provenance and using the existing physical units, filters and branch
  axis. Reused the first-hit and nearest-direction kernels. A sample can omit
  velocities explicitly. The default still measures both vectors.
- Review found false gaps at a decimal cadence limit, a lost growth endpoint,
  a clipped future confirmation interval, weak temporal support, a changed
  query order after deduplication and a missing indication of censored tracks.
  Regression tests cover these cases. Keep the reversible frame in a Pipeline.
- The physical controls, local inputs and limits on interpretation are
  recorded in the paired verification sections. The standalone example
  recovers a 110 kpc truncation and a separate first-apocentre distribution.
  Local data cover at most two outputs per halo, so no orbital radius or
  accretion trend can be inferred for those objects.
- Commands include `uv run --no-sync python examples/splashback.py`,
  `uv run --no-sync python -m pytest -q tests/test_halo_steepening.py tests/test_splashback*.py`,
  `uv run --no-sync python scripts/refresh_disclosure.py` and
  `uv run --no-sync python scripts/build_disclosure.py --audit-docs`.
  Run each test file explicitly where the shell does not expand globs.
- Next, synchronize concurrent changes on main, repeat repository checks
  and request review. The design and the scientific selection criteria
  require human review before merge.
