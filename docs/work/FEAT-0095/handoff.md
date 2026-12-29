## 2026-12-30 — Codex

- State: draft
- Done: documented the requirements and the decision to share orbit measurements, units, fields and detector conventions.
- Next: validate the numerical design against independent synthetic targets.
- Commands: `scripts/locate.py` for the existing potential, integration, frequency and projected kinematics interfaces.
- Failing test: none
- Blockers: none
- Files: FEAT-0095 and ADR-085 in both languages.
- Env: managed Python 3.11 on Windows.

## 2026-12-30 — Codex

- State: in-progress
- Done: built and measured the batched library, sparse contributions, constrained solver, replay, comparisons and figure adapters. Added tilted rings and a stationary rotating triaxial distribution with analytic targets. Documented the choices in ADR-085 and the scientific and cost guides.
- Next: integrate the updated main branch, regenerate the shared inventories, rerun the repository checks and report the code inventory and scientific limits in the PR.
- Commands: used the managed environment for `tests/test_schwarzschild_*.py`, `examples/schwarzschild.py --convergence` with a fresh output directory, the rotating example test and `benchmarks/compare/schwarzschild.py` up to 100,000 columns. The latest documentation contract, science and comparison selection passed 61 cases.
- Failing test: before correction, an extreme light-to-mass coefficient let a feasible vertex dominate the SLSQP stopping scale. A cold aperture could also show spurious finite V/sigma. Both regressions now pass. The initial fast run exposed a nested temporary-directory conflict, an out-of-date catalogue and missing See Also sections. Focused reruns passed using the system temporary directory and refreshed metadata.
- Blockers: no implementation blocker. Human review of the science and API decision remains open.
- Files: `analysis/schwarzschild`, orbit kernels, product blocks, the postprocessor, visualization helpers, examples, guides, benchmark and corresponding tests.
- Env: Windows x64, CPython 3.11.15, headless plotting. Retain only synthetic inputs and results in the public record.
