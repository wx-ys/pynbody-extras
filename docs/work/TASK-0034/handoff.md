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

## 2026-12-27 — Combined review

- State: review
- Pulled `3c868c0` for gas and `887d812` for torque, retaining `24313be` for halo boundaries. Rebuilt the native extension after the gravity changes. The standalone C++ controls and 471 selected regression cases passed on this combination.
- Rebuilt the generated files. Compared 796 routes and 234 registry entries against the three parents, imported all 271 properties and verified every public discovery alias against its owner. The live documentation audit found no issues.
- Reran the two-output calculation on halo 274. The largest relative differences were below `6e-12` for pair torques, `2e-12` for angular momenta and `1e-15` for hydrogen conservation. Reopened an eleven-output saved study. Its receipts survived and both budget modes accepted the measured columns and rejected the position column.
- For 36 randomized periodic timelines with independently permuted rows, changing units, unwrapped centres, irregular times and large integer IDs, all 144 measured budgets agreed with direct sums to `1.3e-14` relative. All 144 position-only calls failed explicitly.
- Next: run the complete integrated test and installation matrix, then verify the reviewed heads on the default branch.

## 2026-12-27 — Native integration regression

- State: review for [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174)
- Both [the torque run](https://github.com/wx-ys/pynbody-extras/actions/runs/52110027585/job/161130633174) and [the joint run](https://github.com/wx-ys/pynbody-extras/actions/runs/52111053502/job/161133930940) failed the same three comparisons of strided views and dense copies. The local native reproduction with contraction enabled matched all three first differing byte offsets.
- `0fcda17` fixed those three cases. With `-O3 -fopenmp -march=native -ffp-contract=fast` the new `test_point_query_layouts` still failed its acceleration comparison. For seed 771 and softening 0.73, independent runs of the two precisions and two quantities all reproduced the remaining mismatch. All 179 differing layout cases in the extended experiment all used Plummer softening.
- Use the same ordered sum of squares for the softening and three coordinates. Retain hardware fusion and the unmodified force law. All four added controls and the native suite passed with contraction enabled. No tolerance changed.
- Files: `cpp/gravity/direct.hpp`, `tests/test_gravity_views.py` and the paired task notes.
- Next: merge the common projection fix from #172, rebuild discovery and verify the complete integrated release.

## 2026-12-27 — Direct trajectory validation

- State: review
- On `6f465ab` the sample mapping rejected an unknown presence flag, but an equivalent direct trajectory silently contributed 24 Msol kpc km/s. Reversed or duplicate snapshots and shortened references also yielded apparently valid results. Shortened status tuples and nested lists raised indexing errors. The expanded integration file reproduced six failures and six passes.
- Validate the measured velocity, mass, position, unmasked boolean presence and snapshot metadata once before reading epochs. The two input forms still share one budget path. A missing epoch remains a gap. The twelve integration cases and 72 related history and budget cases now pass.
- For the previous combined tree at `6f465ab`, rebuilt the release, checked all 533 shared package files in the source archive and installed wheel, and replayed the two-frame check in isolated core and full installations. Both preserved measured zero and rejected missing velocities.
- Commands: `uv run --no-sync python -m pytest tests/test_particle_history_integration.py tests/test_angular_momentum_budget.py tests/test_angular_momentum_flux.py tests/test_splashback_sampling.py`, `uv run --no-sync python scripts/refresh_disclosure.py`.
- Next: check any new functional commits and run the complete local and platform suites on the release candidate.

## 2026-12-27 — Combined release verification

- State: done
- Integrated `24313be`, `6770b93` and `e9d50ae` without changing their branches. The shared projection fix agrees in both histories. Rebuilt discovery, checked all 796 routes and 234 registrations against the three parents, and imported all 271 public properties. The audit reported no documentation issues.
- The first complete local run covered 8,819 cases with no skips. The first corrected integration at `6f465ab` passed all 14 enabled jobs across the [base](https://github.com/wx-ys/pynbody-extras/actions/runs/52114654925) and [extended](https://github.com/wx-ys/pynbody-extras/actions/runs/52114709260) suites. The hosted data job ran 8,815 tests and skipped eight graphics cases covered locally.
- Rechecked the new pair loop in `6770b93` with the integrated softening correction. In two builds, all 506,160 output components matched across layouts. Three standalone native builds passed. The 515 focused tests passed with the rebuilt extension. The saved eleven-output study and the two-output local cohort confirmed both accepted and rejected input paths.
- Commands: `uv run --no-sync python scripts/refresh_disclosure.py`, `uv run --no-sync python scripts/build_disclosure.py --audit-docs` and the platform equivalents of `make cpp-test`, `make check` and `make test-all`.
- Final results and the exact candidate commit are tracked in [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174). Retain the distinction between a missing measurement, an absent particle and a missing output.

## 2026-12-27 — Final trajectory input review

- State: done
- Integrated the final measurement notes from `1b3e54f`. Regenerated the shared catalogue and verified all public names and registrations against the three feature heads.
- At `5af939f`, ten new cases failed. Direct inputs accepted negative, floating-point and boolean snapshot numbers, a missing ID field name and a numeric frame status. Missing IDs or snapshots, malformed field containers, scalar status metadata and invalid receipts led to low-level exceptions.
- Validate the ID column with the existing unique-ID check before inferring its length. Check the ID field name, nonnegative integer snapshot numbers, status and receipt types, and the mass mapping in the same preparation step. Keep rejecting an omitted velocity before accessing the arrays.
- The 22 integrated cases and 72 related checks passed with `uv run --no-sync python -m pytest tests/test_particle_history_integration.py tests/test_angular_momentum_budget.py tests/test_angular_momentum_flux.py tests/test_splashback_sampling.py`. The combined verification and both sets of platform checks are tracked in [PR #174](https://github.com/wx-ys/pynbody-extras/pull/174).
