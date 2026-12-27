## 2026-12-27 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-27 17:13 +08:00 — Codex

- State: in-progress
- Done: linked issue #168 and recorded both specifications on cbdf58f.
  Reserved the identifiers already in use in sibling worktrees when allocating this item.
- Next: run red analytic contracts and record estimator choices.
- Commands: git fetch origin main, uv sync --frozen --all-extras --all-packages
- Env: Python 3.11.15, isolated editable workspace

## 2026-12-27 19:24 +08:00 — Codex

- State: in-progress
- Done: implemented three distinct graph estimators, section profiles, transport,
  directed comparisons and reference histories. Reused grid geometry, existing
  depositions, group masks and the crossing law for oriented surfaces. Recorded
  ADR-077. Added an example, paired guides and five test modules.
- Failing test: the initial skeleton and measurement modules could not collect
  because their public entry points were absent. Nine face and twin-tube checks
  then exposed overshoot from a single local step. Additional checks exposed
  unsupported derivatives, lost matches at full coverage and different choices
  at equidistant segment corners. Seven reversal tests exposed rotated samples
  and inconsistent labels on the same branch.
- Done: bounded refinement in the normal subspace, required derivative support,
  counted complete probe sets, shared the projection tie rule and fixed sampling
  locations for reversed traversal. All 111 filament tests passed. The wider set
  including surface transport, histories, guides, layers and providers passed
  217 tests. The disclosure audit found no issues for 383 entries.
- Commands: `python -m pytest -q tests/test_filament_*.py`,
  `python scripts/refresh_disclosure.py --check`,
  `python scripts/build_disclosure.py --audit-docs`.
- Next: finish the repository checks and independent numerical review.
- Blockers: none.
- Files: `docs/filaments.md`, `examples/filaments.py`, graph and sampling kernels,
  postprocessors, history adapters and public routes.
- Env: isolated Python 3.11.15, local simulation inputs kept outside the change.

## 2026-12-27 20:22 +08:00 — Codex

- State: review
- Failing test: two unit checks lost the field's `a` and `h` factors
  when converting a threshold or profile background. The packaged catalogue
  also needed a refresh after the final source changes.
- Done: resolved the scalar context at the field, rejected conflicting
  factors, verified masked images and checked both flow directions against
  paired particle slabs. Rebuilt the catalogue and found no audit issues
  across 383 entries. The module set passed 116 tests per supported minor.
  The wider check passed 222 tests. Fast suite 8,386 passed, 11 skipped, 71 deselected. Full suite 8,457 passed, 11 skipped.
- Done: checked both installed distributions, repeated the analytical example
  and compared ten local zoom outputs. Verified all 348 station rows and
  192 slab rows on an independent replay. Calibrated angular sampling against
  closed-surface divergence integrals and compared 288 two-peak controls.
- Commands: `python -m pytest -q tests/test_filament_*.py`, the individual
  `make check` commands, `python -m pytest -q --tb=short`,
  `python examples/filaments.py --convergence`, `python scripts/render_index.py`,
  `python scripts/check_docs.py`, `python scripts/refresh_disclosure.py --check`.
- Env: isolated Python 3.11.15, 3.12.16, 3.13.18 and 3.14.10 environments.
  The full local suite ran on 3.11.15.
- Next: human review of ADR-077, especially peak prominence, the support
  denominator and the direction and reference frame of transport.
- Blockers: none.
- Files: `docs/filaments.md` and its translation, ADR-077, the example,
  analysis and numerical kernels, public properties and five test modules.

## 2026-12-27 21:53 +08:00 — Codex

- State: review
- Done: reviewed PR #173 against analytic limits, independent projections,
  zoom-region replay and mixed-resolution grids. Corrected local curvature,
  moment arms, faint-window sums, masked samples and calibrated cuts. Added
  an inclined-tube check for truncation in the normal Hessian. Bounded the
  working sets for basin contacts, segment candidates and masked grid reads.
- Failing test: controls reproduced incomplete folding on a circle, extra
  tracks more than 1.6 kpc from the axis, hidden masks, epoch loss, spurious
  offsets and a lost faint interval. One existing fallback test also caught
  an implicit one-cell padding assumption during the change.
- Commands: `python -m pytest -q tests/test_filament_*.py` in the project
  environment, independent analytic and resolution controls, replay of
  physical rates and orientation controls. All 157 feature cases passed.
- Next: integrate the new main baseline, regenerate shared indexes, rebuild
  the extension and verify the combined tree and both distributions.
- Blockers: none.
- Files: ADR-077, the measurement guide, FEAT-0087, measurement kernels,
  postprocessors and `tests/test_filament_conditioning.py`.
- Env: isolated Python 3.11.15 and double precision analytic controls.

## 2026-12-27 22:57 +08:00 — Codex

- State: done
- Done: integrated main at `b2a92df`, regenerated the combined catalogue,
  preserved named-field recipes and enabled aligned mass and velocity
  weights for derived species. Documented coordinate roundoff, the
  periodic image convention and the limits of the numerical checks.
- Failing test: both roles tried to resolve a computed mass by name or
  accepted invalid inputs. Native and resampled translated circles both
  retained singular strips with a fixed margin. Tests now cover these
  failures and the moment-arm transformation of a winding loop.
- Commands: distribution, lock, lint, type, documentation and disclosure
  checks, plus fast and full tests in the project environment. The
  reports contain 8,529 and 8,600 passes respectively, with no skips.
  All 166 filament tests, 400 affected-area tests and 210 integration
  tests per interpreter passed. Both installed distributions reproduced
  the recipe, epoch, species and curvature checks. Replayed five local
  tables with 1,206 rows. These counts overlap.
- Next: confirm final PR checks including the cross-platform and full
  suites before integration. Recompute affected cached measurements from
  their original inputs.
- Blockers: none in local checks.
- Files: ADR-077, FEAT-0087, paired measurement guides, catalogue, field
  adapters, kernels and `tests/test_filament_*.py`.
- Env: project Python 3.11.15 with optional table support, isolated
  3.12.16, 3.13.18 and 3.14.10 runs and two local zoom regions.

## 2026-12-27 23:59 +08:00 — Codex

- State: done
- Done: integrated the angular budget and halo histories through
  `b6ceda2`. Kept the mesh origin and a single crossing law. Shared
  timeline collection, retained both sets of public routes and rebuilt
  the combined catalogue. Kept corner coordinates for interpolation
  and leaf assignment to avoid re-expanding linear indices.
- Failing test: all three disk and triangle comparisons stopped on a
  missing mesh angular origin in the pre-integration implementation.
  Four grid cases reconstructed between 22 and 369 indices each.
- Verification: the comparisons now agree in both crossing directions
  and for a comoving surface. Measured 256 additional moving sections
  and checked 1,536 positive persistence pairs by independent component
  growth. Cross-checked 625,580 samples and deposits and 216 mesh
  results. The local suite passed 8,947 fast and 9,018 full cases with
  no skips. The latter includes the former. 169 filament tests, 528
  affected tests and 280 integration tests per interpreter passed.
  Two installed packages replayed the moving-frame example. Checked 105
  raw or gridded arrays and all 1,206 table rows after integration.
- Next: verify the final PR and extended CI runs at this head. Recompute
  previously affected measurements from their inputs.
- Blockers: none in local checks.
- Files: ADR-077, FEAT-0087, both measurement guides, surface and
  history analysis, spatial kernels, the catalogue and tests in
  `test_filament_measurements.py` and `test_spatial_fields.py`.
- Env: isolated 3.11 through 3.14 environments, rebuilt native extension
  and standalone gravity controls at one through four threads.
