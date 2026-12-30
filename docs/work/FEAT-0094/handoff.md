## 2026-12-30 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-30 — Codex / development and validation

- State: in progress on an independent worktree started at 34a3f2fb.
- Done: reproduced the missing symbols, compared analytic, quadrature, local separation and integrated estimates, added shared branch inversion and three-reference stellar histories. Proposed ADR-090. Reviewed the spherical and oblate canonical transformations, turning limits, ID and formation clocks, and measured support. Checked both guides by running their ten paired code blocks.
- Next: integrate the latest main, regenerate shared outputs, repeat checks and submit for review.
- Commands: ran the focused orbit, stellar and workflow suites, the runnable example, and the comparison benchmark with and without local measurements. Replayed two measured systems, an eight-interval stellar history, independently binned masses and covariance sums, a centre interpolation holdout and a matched-time frozen-field control. Inputs and particle results stay local.
- Failing test: the first broad run overlapped development. It recorded five failures among 9,516 executed tests. The new zero-point and adiabatic convergence tests exposed real errors and passed after correction. The packaged catalogue and measurement links need regeneration after integration. The retention fixture could not clone a temporary local repository inside the sandbox and passed separately with ordinary local process access.
- Blockers: no implementation blocker. Numerical convergence does not bound action errors in a general field. Human scientific review remains open.
- Files: see the paired actions and migration guides, ADR-090 and their linked examples, tests and benchmark.
- Env: managed Python 3.11, noninteractive figures, built native modules.

## 2026-12-30 — Codex / numerical review

- State: implementation under review on the integrated base dcd09fde.
- Done: checked the cold radial time integral and both phase branches, the box and loop limits of a separable oblate field, the centred cylinder, the independent whole-turn sampling test and separate held-out frequency coverage. Reproduced a missing inner solution and a spurious unique solution where a fitted force reverses. Resolved these in the shared ring sampler while retaining requested knots and keeping measured gaps. Added a direct check of the circular equations to the benchmark.
- Next: rerun the focused and repository checks and the end-to-end comparison from original snapshots, then open the PR and record the final results.
- Commands: ran the paired guide examples, the short orbit and curve benchmark, two disjoint frozen controls, orbit phase and fit comparisons, multi-epoch mass and radius budgets, and the optional table tests. All 101 optional table checks passed. The supplied grids, empirical speeds, changing centres and cohort choices were varied separately.
- Failing test: before correction the new zero-spin, sampling, zero-drift and force-edge regressions failed. Staged checks passed for 70 action and workflow cases and 52 guiding, stellar and migration cases. After integrating main, the fast suite had 9,698 passes, 11 skips, 74 deselections and one failure. A repository link check treated two adjacent factors of the same equation in the paired guides as a file link. The corrected expression separates those factors.
- Blockers: none for the implementation. Human scientific review of ADR-090 is pending.
- Files: paired action, migration and stellar guides, benchmark, guiding and action analyses, their kernels and regression suites.
- Env: managed Python 3.11 on Windows. Raw inputs, intermediate arrays and figures remain local.

## 2026-12-30 — Codex / integrated review

- State: review in [PR #184](https://github.com/wx-ys/pynbody-extras/pull/184) from the independent worktree on `codex/actions-radial-migration`. Integrated f35bdbae at 4f79e9c9.
- Done: reused the prepared orbit field, checked launch circularities against the static orbit library, measured replayed phases and tested the distinction between canonical frequencies and projected harmonics. Checked both senses of motion, the meridional transition and local Poisson brackets. Added the two-sided aperture example to both guides.
- Evidence: replayed the complete measurement from original local inputs. The two integration bases agreed byte for byte on all common numerical arrays, portable measurements and figures. Tested velocity reversal, reflection, arbitrary azimuth, mixed units and batch permutations. Verified the signed and absolute changes by integrating directional fractions over radius. The matrix and 60 independent aperture budgets closed with both endpoint masses, births, entries and losses. Independent torque integration and successively smaller output intervals in a controlled rotating model isolated a short reversal near pericentre. A reference change can reverse the sign of a small net transfer.
- Commands: ran the managed equivalents of `make docs-index`, `make check` and `make test-all`. The full suite passed 9,857 cases with 11 optional table skips. The fast selection passed 9,782 cases with 11 skips and 75 deselections. The full run reported four warnings and the fast run reported two. The focused, related orbit and particle, integration and guide runs passed 119, 203, 263 and 65 cases respectively, with overlap. Ran the standalone example, 13 paired snippets and the comparison benchmark. Verified the catalogue, public imports, import graph against f35bdbae, recipe replay and all changed handwritten source formatting.
- Failing test: a single dominant line would miss the weaker fundamental in the inclined-orbit control. The new regression passed on both senses of rotation. Early local-only scripts used a stale plot path, failed on an empty spectral intersection or imported an absent index. Each was corrected and rerun. An early inventory preceded the second birth extraction. Two old spectral filenames proved to be exact duplicates, now checked against both copies. An initial audit command was incomplete and was repeated against the integrated base. Earlier failures and fixes are recorded above.
- Next: inspect the final checks on PR #184 and obtain scientific review of ADR-090, especially the singular limits, aperture support and the order of the pole and field changes.
- Blockers: no implementation blocker. The automated reviewer skipped the large diff. No independent human sign-off. Endpoints and approximate actions alone cannot establish trapping, diffusion or irreversible heating.
- Files: paired actions and migration guides, ADR-090, `examples/actions_and_migration.py`, `benchmarks/compare/actions.py`, orbit and history analyses, kernels and regression tests. Raw inputs and particle-level evidence remain local.
- Env: Windows x64, managed Python 3.11.15, native modules, headless plotting.

## 2026-12-30 — Adaptive field integration

- State: integrated main 0622c5f7 in fe829257 with updated criteria for FEAT-0097 interoperability. Review continues on [PR #184](https://github.com/wx-ys/pynbody-extras/pull/184).
- Done: checked both endpoints of the same cohort for fitted force decisions, point and orbit coverage. Kept original fit information separate after projection. Added even axial fitting and shared the harmonic selection between the independent projection and adaptive statistics.
- Evidence: compared full and restricted moments including resampling. Tested the averaged force separately from the original softened particle force. Checked an independent mass-ring sum against direct angular quadrature. Repeated the test with stricter selection on fresh validation positions. A numerical solution can outlive a failed force test.
- Commands: the focused run including measurement benchmarks passed 140 cases. Related field, orbit, stellar and particle checks passed 379. Integration checks passed 272. All 15 guide blocks ran in both languages. The import audit and the 405-tool documentation audit passed.
- Failing test: initial checks dropped decisions on tracks and in aligned references. The tilted circular counterexample passed an incorrect height test in three methods. A new projection required the direct and statistical restrictions and the coefficient cost to agree. Repaired and retested. Large measured toys need an explicit inline limit for signature reconstruction.
- Next: run the full repository checks and repeat the raw-input experiments on this integrated revision. Keep older evidence separate.
- Blockers: no implementation blocker. Independent scientific review remains open.
- Files: paired guides for actions, migration, orbits and adaptive fields, ADR-090, the action quality and projection tests, field kernels, analyses and postprocessors.
- Env: managed Python 3.11, independently rebuilt native field evaluation and local-only simulation inputs.

## 2026-12-30 — Integrated actions and migration verification

- State: open for review in [PR #184](https://github.com/wx-ys/pynbody-extras/pull/184). The independent branch includes main 1c8e0476 through 6570402d. The final numerical checks use c8bcfd01 and b9137bd0.
- Done: showed a change of sign in the flat-curve example, added an independent section example, checked the two orders of changing pole and field, reran the raw measurements and exercised the isolated distribution. Regenerated the paired catalogues after integration.
- Evidence: the two independent reductions agree on the common numerical results, histories and figures. Changing reference order can reallocate individual contributions. Doubling the quadrature order preserved the sign changes on common support while changing the focus altered their membership. Reusing measured rings preserved guiding radii and local circularities. The full aperture comparison confirmed the sensitivity of the small mean guiding displacement to reference and membership. The action masks changed the distribution of guiding displacements. Independent force inversion recovered low angular momentum roots below the smaller sample grid. Tighter orbit tolerances preserved the selected sections. A displaced loop could pass an area comparison and fail to trace the full vertical cycle. Estimated errors of small components depended on the interval, sampling and harmonic order of the fit.
- Commands: ran the managed equivalents of `make docs-index`, `make check` and `make test-all`. The fast selection passed 10,004 tests with 11 skips, 76 deselections and two warnings. The full selection passed 10,080 with 11 skips and four warnings. With optional tables, all 10,091 passed with four warnings. The focused, related, integration and documentation selections passed 144, 379, 272 and 65 cases with overlap. Ran both standalone examples, 17 examples in each language, the benchmark and the import, dependency and catalogue checks. The isolated installation ran both standalone examples and decoded a portable history. Recomputing the two-epoch and nine-epoch series with the isolated binary also reproduced both portable histories byte for byte.
- Failing test: the new section tests first failed to import the example. The four cases now pass. An earlier optional run stopped after showing two failures in the postprocessor boundary checks. The detailed traceback was lost. All 14 cases passed on immediate isolated rerun and in the integrated suites. A local full-aperture cohort check rejected tiny negative ages from floating point conversion at the last snapshot. Those stars were all new births. Retained the birth ledger and used the matched IDs for the cohort inputs. An isolated interpreter used the system encoding for a dependency file. Repeating the installation check with explicit UTF-8 succeeded.
- Next: obtain independent review of ADR-090, especially the meridional transition, the definition of a section cycle, finite sampling of stable circular branches and the support and order of reference changes.
- Blockers: no known implementation blocker. The automated reviewer skipped the large change. Numerical agreement does not establish resonance capture, irreversible heating or a unique attribution to the reference field.
- Files: paired action, migration and stellar guides, `examples/action_sections.py`, `examples/actions_and_migration.py`, `benchmarks/compare/actions.py`, orbit and history analyses, kernels and regression tests. Simulation data and detailed measurements remain local.
- Env: managed Python 3.11.15 on Windows x64 with native modules and headless plots.

## 2026-12-30 — Endpoint matching over a longer timeline

- State: [PR #184](https://github.com/wx-ys/pynbody-extras/pull/184) is open for review. Main 8cc2bca7 is integrated at 4711ea30. Guide and regression checks use af506505.
- Done: preserved both sets of exports, regenerated shared catalogues and documented the limitation of multiplying adjacent conditional tables. Added a three-epoch regression with reordered IDs for both radii. Repeated the raw reduction, all aperture inversions, independent orbital sections, reference-order and rotating controls. Extended time sampling with no thinning for fixed-field guiding radii and a matched smaller set for all action estimates.
- Evidence: the isolated build reproduced both serialized histories. Direct ID matching preserved initial bins in the synthetic return experiment. The adjacent product lost this information while passing the final mass check. More frequent measurements revealed temporary losses, returns and changes in the sign of angular momentum. The integrated mass and angular momentum changes closed on each schedule.
- Commands: managed equivalents of `make docs-index`, `make check` and `make test-all`, two examples, paired guide blocks and the wider orbit and history suites. The fast run passed 10,072 with 11 optional skips and 76 deselections. The default full run passed 10,148 with 11 skips. With optional tables all 10,159 passed. The full runs each reported four warnings.
- Failing test: the independent grid audit initially assumed every missing root lay below its first node. Some tracers had nonnegative energy in the adopted field. Recomputed energy and escape speed independently and verified that extending the grid preserved their exclusion. The earlier interrupted optional run remains documented above.
- Next: obtain independent scientific review of ADR-090, including singular and resonant orbits, field support and the effect of changing the reference or the selected cohort.
- Blockers: no known implementation blocker. The automated reviewer skipped the large diff. Discrete observations cannot establish irreversibility or the unique cause of a change.
- Files: paired migration guides, `tests/test_radial_migration.py`, paired work records and generated indices. The numerical inputs, detailed results and evidence manifests remain local.
- Env: managed Python 3.11.15 on Windows x64. The independent distribution used a fresh native build and explicit UTF-8.

## 2026-12-30 — Gravity sampling and migration bins

- State: [PR #184](https://github.com/wx-ys/pynbody-extras/pull/184) is open for review. Integrated 3fa9305d at 0b74fc25 and tested 08d10238.
- Done: checked both parent trees and the merged native core. Guarded action integrals against receiver-dependent potentials. Added `nphi` to both midplane measurements while preserving the cardinal default and recipe identity. Documented the effect of moving radial bin edges.
- Evidence: a three-orbit Kepler control agreed after switching to independent probes. Signed forces, rotated fourfold symmetry and zero-softening coincidences have explicit regressions. Nine earlier keys replayed exactly. Synthetic matrices agreed with weighted analytic averages when the bin edges shifted.
- Commands: managed equivalents of `make docs-index`, `make check` and `make test-all`, standalone native tests, 314 focused checks, 758 related checks and 272 integration checks. Both examples and 20 guide blocks per language passed. The fast run passed 10,451 with 11 skips and 76 deselections. The full run passed 10,527 with 11 skips. With optional tables all 10,538 passed. The two full runs each reported four warnings.
- Failing test: the original particle-field probe changed with grouping. The new sampler cases initially failed because neither measurement accepted `nphi`. Fixed both owners and repeated the regressions. A worktree-local temporary directory enabled the native rebuild. The earlier interrupted optional run remains documented above.
- Next: independent scientific review of ADR-090, particularly singular limits, assumptions on fields, reference changes and sample selection.
- Blockers: no known implementation blocker. Automated review skipped the large diff. Numerical consistency cannot establish a unique physical cause for an individual trajectory.
- Files: paired guides for actions, fields and migration, `tests/test_action_workflow.py`, `tests/test_disc_dynamics.py`, `tests/test_radial_migration.py`, the work records and generated indices. Detailed measurements and data remain local.
- Env: managed Python 3.11.15 on Windows x64. The isolated build used a fresh native binary and explicit UTF-8.
