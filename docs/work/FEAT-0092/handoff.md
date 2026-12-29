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

## 2026-12-30 — Codex

- State: review
- Done: integrated main at 34a3f2fb, rebuilt the shared indexes and checked all registered stellar image measures. Added optional finer PSFs, sparse point responses, stable extreme-count likelihoods and a separate small-sample information criterion. At FWHM 1.25 pixels the median absolute fractional flux error over 25 point positions was 15.32% at native sampling and 0.36% at eightfold sampling. In a controlled disk experiment BIC preferred the extended model in 128 of 128 injections. For pure disks, BIC and AICc preferred the extended model in zero and eight of 119 comparable draws respectively. Nine draws were inconclusive.
- Next: review the detector, likelihood, calibration and persistence decisions in [ADR-084](../../adr/0084-photometric-decomposition.md) and check the merge base and CI in [PR #181](https://github.com/wx-ys/pynbody-extras/pull/181) before integration. Rebuild shared outputs if the base moves.
- Commands: the managed equivalents of `make check` and `make test-all` passed. The fast run passed 9,598 with 11 optional skips and 74 deselections. The all-marker run with optional table support passed 9,683. Also passed 153 focused cases, 496 integration cases, six paired guide examples, the standalone example, both typing commands, the import check, documentation retention, catalogue audit and isolated distribution checks. At 128 by 128 pixels the median projected, joint and fixed-geometry fits took 984, 1363 and 10 ms over three warm runs.
- Failing test: none outstanding locally. New tests first demonstrated missing sampling and correction options and errors at extreme counts. A run spanning guide edits failed the catalogue equality test. Rebuilt the catalogue and checked it independently. A temporary local clone needed normal process access. Retention flagged a missing parallel item before the base integration. The full run has four existing warnings involving empty input, a deprecated accessor and unit inference.
- Blockers: human review remains pending. Geometry shared across bands and the detector response are assumptions. Correlated noise and alternative local optima can dominate local errors. A projected label does not imply a kinematic assignment.
- Files: see the promoted guides, numerical tests and benchmark in meta.json. Keep raw measurements and local validation outputs outside the repository.
- Env: Windows with managed Python 3.11.15 and the native extension. Independent uncompiled Python 3.12 and 3.14 environments ran the same focused tests with the native isophote initialization skipped.
