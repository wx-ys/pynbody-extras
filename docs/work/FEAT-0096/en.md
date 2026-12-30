# FEAT-0096 · Calibration and correlated noise for photometric decomposition

[简体中文](zh-CN.md)

## Context and goal

Extend FEAT-0092 on the existing image, fit, comparison, recovery and Study
paths. At dcd09fde the public experiment fixes disk centre, axis ratio and
orientation. Only 119 of 128 pure disks had comparable fits. Zero BIC selections
in those 119 leave nine unresolved, even before allowing more geometry.
There is no calibrated decision, correlated likelihood or repeated-fit interval.

## Reproduction

Run `uv run --no-sync python benchmarks/compare/photometric_decomposition.py --draws 16`.
Check the pure-disk denominator separately from the injected bulge. Inspect
`experiments.recover`, `compare` and the Gaussian objective in `_data.py`.

## Acceptance criteria

- [x] Refit every null and competing specification with the same initialization,
  starts, geometry search, constraints, optimizer, acceptance and scoring rules
  on every noisy image. Include disk, bar and ring hypotheses, true nulls,
  supplied controls, approximate fitted nulls and custom draws and statistics.
  Re-select among multiple host laws on both sides of the contrast. Test
  this on a mixed population and check each host separately.
- [x] Separate training from held-out null and injection streams. Report raw
  three-way decisions, failures, empirical false-positive rate, completeness,
  threshold, interval estimates, parameter bias, coverage and conservative
  bounds with missing draws. Verify the finite-sample rule and calibration.
- [x] Test repeated-fit intervals independently. Vary disk and bar centres,
  axis ratios, angles and scales, depth, footprint, PSF, sky and noise. Include
  different radial laws, spiral arms, ring, envelope, dust and neighbour.
  Distinguish intrinsic inputs, projected parameters and dynamical membership.
- [x] Support known fixed Gaussian covariance, consistent noise generation and
  deliberate mismatch. Verify whitening of data, design and residuals,
  normalization and valid-pixel marginalization against direct solves. Measure
  periodic, memory-bounded large images and numerical error. Preserve existing
  independent objectives and old results. Check settings identity, unit
  conversion, comparison, image and joint Posts, pipeline and Study replay.
- [x] Measure time and peak memory for rendering, response, Jacobian, linear
  and nonlinear solves, uncertainty and recovery on 64, 128, 256 and 512
  pixels per side and multiple bands. Profile caches, derivatives, PSF reuse,
  draw concurrency and thread limits. Verify performance changes separately
  against reference predictions and inference. Give distinct solvers and
  precision distinct recipe identities. Justify any native work with evidence.
- [x] Deliver paired guides, decision, reproducible examples, benchmarks,
  focused and integration checks, catalogue, full suite and a pull request.

## Design and limits

Keep numerical imaging independent of calculators. Use existing hosts and
portable results. Limit the likelihood to fixed covariance. Posterior inference
requires explicit priors and separate validation. Use synthetic public evidence
and keep local data private. See [handoff](handoff.md).

## Review

The [guide](../../photometric_calibration.md) and [example](../../../examples/photometric_calibration.py)
show the direct workflow and the named Post. [ADR-091](../../adr/0091-photometric-calibration.md)
records the assumptions. The [validation report](../../../benchmarks/photometric_validation.md)
separates search calibration, coverage tests and performance. The empirical
rates apply to the stated detector and search. Review the failure bounds,
the periodic boundary and mask limit, and the optional solver before
integration. Keep the original solver as the default. See the handoff for
local checks and remaining review.

[PR #185](https://github.com/wx-ys/pynbody-extras/pull/185) includes main at f35bdbae. The integrated build passed
354 focused tests, 9,777 fast tests and 9,863 tests with data and pandas.
The isolated core and full installations both passed.

After #183 merged, the branch integrated 0622c5f7. Regenerating the
shared indexes preserved both features. After rebuilding the extension,
384 photometry, orbit and potential tests passed.
