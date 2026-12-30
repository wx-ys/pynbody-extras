## 2026-12-30 — (agent / device)

- State: draft
- Done: created the work item
- Next: fill in the acceptance criteria
- Commands:
- Failing test: none
- Blockers: none
- Files:
- Env:

## 2026-12-30 — Codex

- State: in-progress
- Done: verified origin/main at 4ebce39a, created a separate worktree and reserved FEAT-0093. Read the four supplied papers, complementary methods and local force, timeline and transport contracts.
- Next: record the scientific decision and test exact collisionless controls.
- Commands: uv sync --locked --all-packages --all-extras, scripts/locate.py TensorVirial, GravitationalTorque and SurfaceTransport.
- Failing test: the baseline lookup found no TensorVirial definition.
- Blockers: none. Human scientific and interface review belongs in the PR.
- Files: FEAT-0093 specifications and metadata.
- Env: managed Windows Python 3.11.15 with native extensions.

## 2026-12-30 — Codex, implementation and regression

- State: in-progress
- Done: implemented the shared gravity selection, live and archived tensor measurements, tracked and sampled histories, fixed control volumes, MHD stresses and surface fluxes. Added paired guides, a reproducible rotating figure, shared components, a gas stream, convergence controls and a benchmark. Tested two local simulations with disjoint sources, fixed and changing cohorts, a shared inertial gas mesh and independent local polynomial fits. Individual measurements remain private.
- Next: integrate the latest main, regenerate shared outputs, rerun checks and submit the decision and science for review.
- Commands: run the tests listed in the tensor virial section of tests/README.md, the example and benchmark in the guide, the two type checks, the disclosure checks and the full repository suites.
- Failing test: an independent replay found that moving common solver settings had reordered two keyword-only torque parameters. Preserved the order and pinned both constructors and their default keys. Ten earlier recipes now reproduce their signatures and original numerical products exactly. Kept regression cases for missing velocity, incomplete gas fields, frame changes, membership drift and area loss. The first fast run passed, then the catalogue check detected stale source locations after editing. Regenerated the catalogue.
- Blockers: none. Force completeness and resolution remain physical limitations. A valid time stencil alone cannot certify a closed budget.
- Files: docs/adr/0092-tensor-virial.md, docs/tensor_virial.md, their translations, the virial modules in analysis, kernels and extensions, and the associated examples and tests.
- Env: Windows, managed CPython 3.11.15, no new dependencies or native code.

## 2026-12-30 — Codex, adaptive field integration

- State: in-progress
- Done: integrated main at 0622c5f7. Renumbered this decision as ADR-092 to leave the existing orbit decision intact. Rebuilt the native dependency changed upstream. Preserved the adaptive field selection, the validation decision, and counts and masses in the sampled range for each receiver set. An archived torque can project the coverage onto a new ID subset.
- Next: finish full regression, check the local measurements and publish the independent PR.
- Commands: ran focused gravity, virial and torque tests, replayed earlier recipes, ran the two guides, measured the harmonic bar and accelerating stream, and compared all four observer frames with independent trajectories.
- Failing test: a new central mass control first exposed a missing adaptive decision, then a stale field ID on replay. Integral floating-point parameters were being restored as integers. The literal model now recovers its physical scalar types. The test also rejects modified coefficients. The focused set passed 117 tests. An interrupted full run had no terminal summary and is excluded.
- Blockers: none. The sample bounds give a coarse spatial check. They do not guarantee local accuracy.
- Files: shared gravity selection, torque and virial results, paired virial guides, tests/test_virial_gravity.py and the generated catalogue.
- Env: managed Windows CPython 3.11.15, locked packages.

## 2026-12-30 — Codex, PR #187

- State: review
- Done: integrated main at 1c8e0476, regenerated the shared outputs and opened PR #187. Tested irregular trajectories in four observer frames, the rotating figure and fixed gas controls. Checked two local simulations across source and receiver cuts, force models, resolution, cohort identity and stored results. Measured blocked reductions and the cost of reusing a tracked torque.
- Next: review the observers, disjoint sources, derivative masks, gas traction signs and public interfaces. Leave the merge to the maintainer.
- Commands: ran the Makefile equivalents for docs-index, check and test-all, the private import boundary and documentation retention checks. 949 integration tests passed. Fast suite 9,930 passed, 11 skipped and 76 deselected. Full suite 10,006 passed and 11 skipped. With pandas 3.1.2, 10,017 passed. Without native code, 45 focused tests passed and 6 skipped. Both guides ran against prepared inputs.
- Failing test: none outstanding. Earlier constructor order, adaptive field replay and catalogue failures are covered. Replayed ten original torque recipes. Digest-only inputs require a pinned result or the original arrays. Large selections were checked with a registered physical selection, a reopened database and a saved field.
- Blockers: none for review. The halo fits have explicit validation decisions. A complete gas force and mass-source budget was unavailable. Sampling and cadence can limit every comparison.
- Files: see the promoted decision, guides, example, benchmark and five focused test modules in meta.json.
- Env: managed Windows CPython 3.11.15 with the locked native build and snapshot fixtures. Local validation files are ignored.
