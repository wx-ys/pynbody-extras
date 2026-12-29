## 2026-12-29 — Codex

- State: in-progress
- Done: reproduced missing single-image and joint measurements on 4ebce39a and recorded the bilingual specification and ADR-084.
- Next: validate the shared detector model on analytic sources and local measurements.
- Commands: `scripts/locate.py PhotometricDecomposition` had no matching measurement on the base revision.
- Failing test: the new image operation could not be imported.
- Blockers: none for implementation.
- Files: FEAT-0092, ADR-084 and the imaging owner map.
- Env: independent branch and worktree with the managed Python environment.

## 2026-12-30 — Codex

- State: review
- Done: added the calibrated image model, constrained solvers, per-band inference, response and fit diagnostics, repeated recovery, image and named-band Posts and a portable result. Kept the required retirement of 18 expired records in bc6ca4f3. No simulation products, cutouts or local figures are tracked.
- Next: review ADR-084, especially units and detector sampling, the interpretation of ratios, the solver boundary and recipe replay. Check the final branch against the current base.
- Commands: the example and all six bilingual code blocks ran with supplied detector inputs. The analytic benchmark exercised 16 controlled conditions with 16 paired draws per condition. An all-marker run with optional table support passed 9,594 tests before the final diagnostic and quadrature cases were added. Repeat the gates on the final source.
- Failing test: the initial plan signature differed from the registered settings. The host test now checks every option. The temporary clone test passed with normal process access. A fresh process resolved both initial image import orders after a run spanning a change to the provider imports. The private-import comparison now passes. Regressions cover the previously missed narrow sources, PA scaling on translated axes, tied odd modes, discontinuity at zero boxiness, spurious nonzero counts outside finite support and erased Gaussian tails.
- Blockers: human review remains pending. Component labels are conditional on the model and projection. A local covariance omits correlated noise, resolution errors and alternatives with distinct geometry.
- Files: see the paired guides, decision, example, benchmark and tests in meta.json. The numerical owner is `pynbodyext/imaging/photometry`. Host settings live in the image adapter. The measurement codec uses the existing trusted value route.
- Env: Windows, managed Python 3.11.15, local native build and test data. Numerical checks use one linear algebra thread.
