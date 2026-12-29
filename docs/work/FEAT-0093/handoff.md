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
