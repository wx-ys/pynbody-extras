## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 10:35 +08:00 — Codex @ Windows

- State: in-progress
- Done: linked #162, reserved FEAT-0083 after concurrent FEAT-0082, inspected the solver and local split snapshots.
- Next: reproduce missing API, then validate models, integration and frequency measurements in sequence.
- Commands: uv sync --all-packages --all-extras --frozen
- Blockers: none
- Env: Python 3.11.15, native gravity available

## 2026-12-27 10:50 +08:00 — Codex @ Windows

- State: in-progress
- Done: verified the analytical profiles, fixed-step integrations, off-bin lines and family fixtures. Compared seven fits on each of two local snapshot selections.
- Failing test: missing PotentialExpansion, OrbitIntegration and FrequencyMap imports in sequence, followed by an unsupported classify option. 51 focused cases now pass.
- Evidence: the 95th percentile of maximum relative energy drift reached 0.03664 in the larger static sample even at 0.5 Myr. Repeated evaluation of its mixed field took 18.4 s for 96 orbits and 16,384 leapfrog steps on this machine.
- Next: test adaptive integration on those same initial conditions, gate classifications on conservation and accelerate the repeated field evaluation under ADR-073.

## 2026-12-27 11:19 +08:00 — Codex @ Windows

- State: in-progress
- Done: implemented the shared force interface, optional native evaluation, adaptive integration, signed line extraction, paired half-window spectra and conservative family diagnostics. Added both guides and the synthetic example.
- Evidence: the new tests reproduced missing cylindrical calculator and direct reference support, unit conversion on rotating views, lost very small signals, malformed archives, missing core basis and absent bar-axis control. Corrected the angle fixture to test the unit conversion separately from an exact quarter-turn. Checked 50 example statements and all five identical guide blocks.
- Finding: on an independent sample the global expansion's central force differed substantially from direct softened gravity. Comparing the same ring grid computed by tree and direct sampling showed sensitivity to numerical differentiation near the axis. Test that region separately.
- Next: refresh against the latest main branch, rebuild the extension with both spherical bases and verify the full suite and local orbit ensembles.

## 2026-12-27 11:44 +08:00 — Codex @ Windows

- State: in-progress
- Done: rebuilt the native extension, added radial and signed azimuthal lines independent of family classification and checked two zoom-in selections. Compared three 96-tracer ensembles under different tolerances and output cadences. Recorded results in both specifications.
- Failing tests: an empty radial axis raised IndexError before validation. A reciprocal peak exchange retained a family label. The example omitted the frequency change after timestep refinement. Both array and calculator entry points rejected the cylindrical option.
- Evidence: 95 orbit tests and 11 guide tests passed, including independent multipole normalization by integrating field energy. In the source-only 3.14 environment, 77 orbit tests passed and 18 native-only tests skipped. The same saved fields reproduced accelerations within 5.1e-11 (km/s)²/kpc and positions within 7.2e-15 kpc on a 128-step replay.
- Commands: uv run --no-sync python -m pytest -q tests/test_orbit_*.py tests/test_smooth_potential.py tests/test_package_guides.py. Checked lock, metadata, lint, both type checks, documentation pairs and generated catalogue. The standalone gravity tests passed.
- Next: complete the full suite, check sensitivity to spatial sampling and request human review of ADR-073 and the native evaluator.

## 2026-12-27 12:19 +08:00 — Codex @ Windows

- State: review
- Done: opened #164 for #162. Verified the initial branch on the four supported Python versions in PR checks and ran the local full suite. Added a selectable gravity sampling kernel and a full-spectrum comparison across repeated measurements.
- Evidence: the initial full run passed 8,277 tests with 11 skips. All five automatic PR jobs passed on 6ccb233. Sampling 2,048 additional stellar potentials after a separate zero-point fit showed large changes in the central residuals when the assumed softening was varied. A cadence comparison exchanged two lines of nearly equal amplitude.
- Failing tests: the direct and cylindrical calls rejected kernel. Two maps could not be compared. A comparison of orientations separated by 360 degrees initially rejected the rounded angle conversion.
- Verification: 101 orbit and 11 guide cases passed. The source-only 3.14 run passed 80 and skipped the 21 native-only cases. The same full-window comparison also recovered the cadence exchange in the local rotating sample.
- Next: check the final installations and suites, repeat the angular sampling and grouped softening tests and retain human review for ADR-073.
- Env: Windows, managed 3.11.15 and 3.14.7 environments. No particle data or fitted models in version control.

## 2026-12-27 13:16 +08:00 — Codex @ Windows

- State: review
- Done: tested the epicyclic limits of both reloaded monopoles for prograde and retrograde tracers in two frames. Added matched softening, angular sampling, truncation, single-tracer and zero-pattern-speed controls to the two specifications. Kept particle IDs, fields and trajectories local.
- Evidence: 199 of 288 tracers passed all four baseline frequency checks. Fixed softening classes improved agreement with the stellar potential differences in both selections. At 64 azimuths, changing the grouped field from order 8 to 24 kept all three lines within 1% for 30, 69 and 66 of 96 tracers respectively. Remeasured the three higher-order maps from the saved trajectories.
- Verification: 104 orbit and 11 package guide tests passed. The installed native 3.14.7 build passed 104 orbit tests. Its source-only counterpart passed 83 and skipped the 21 native-only cases. Installation probes, standalone gravity, metadata, lock, lint, typing, disclosure and documentation checks passed. The five automatic PR jobs on f3fc95a passed.
- Full suite: one intermediate run overlapped catalogue changes and flagged a stale catalogue. After regeneration the isolated catalogue check and a clean full run passed. With the epicyclic tests and optional table support the final 3.11.15 run passed 8,299 tests with 13 existing warnings and no skips.
- Next: obtain human review of ADR-073, including the optional native evaluator, before merging #164.

## 2026-12-28 — integration check

- State: done
- Done: Confirmed #164 in the first-parent history at `8eea79f`.
- Next: Maintain docs/orbits.md and its regression coverage.
