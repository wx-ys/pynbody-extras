# ADR-084 · Inferring projected structure from detector pixels

[简体中文](0084-photometric-decomposition.zh-CN.md) · FEAT-0092 · Proposed for review

## Decision

Use [numerical imaging](../../pynbodyext/imaging/photometry/__init__.py) to render and
fit a finite `ImageData` footprint. The image postprocessor and the named-band
postprocessor bind the same settings to existing calculators. This follows
[ADR-056](0056-simulation-imaging-and-figures.md). Keep the value codec independent
of fitting and plotting. A stored measurement includes observed-frame maps,
per-band PSFs, model specifications, effective constraints and diagnostics.
Recipe replay uses declared inputs and static responses. Reading a pinned value
does not rerun an optimizer.

Treat the image as a linear measurement in its detector frame. The radial
law owns both shape and normalization. Pixel integration covers all the
source pixels required by all bands, including those outside the measured
footprint. Apply the existing PSF convolution separately for each distinct
response. Selection acts on the likelihood after convolution. A source flux
is the integral of the intrinsic component over the entire plane. Aperture
fractions use the convolved image. Both exclude the sky.

For a supplied PSF sampled more finely than the detector, integrate on
the finer grid and convolve before summing detector pixels. Use a common
padded support at each sampling scale, keeping physical limits and the
noise objective on the native detector. This covers off-centre point
sources without local patch seams. Memory and work increase with the number
of fine cells. Store the ratio with each response and include it in
observation comparisons.

Report AIC and the conventional small-sample AICc adjustment separately.
[Hurvich and Tsai (1989)](https://doi.org/10.1093/biomet/76.2.297) derive a
bias adjustment for regression and time series. In nonlinear count and
bounded fits treat the adjustment as a sensitivity check. A positive
denominator alone cannot establish a calibrated ranking.

## Evidence and alternatives

| Question | Evidence and choice |
| --- | --- |
| Which shapes can bias a bulge fraction? | [Peng et al. (2010)](https://arxiv.org/abs/0912.0731) describe non-elliptical isophotes and truncations. [Gao & Ho (2017)](https://arxiv.org/abs/1709.00746) examine omitted rings, lenses and disk breaks. Support these alternatives explicitly and retain component labels as hypotheses. |
| What should be minimized? | [Erwin (2015)](https://arxiv.org/abs/1408.1097) illustrates the dependence on the noise model, including bias in low-count fits. Use a Poisson deviance for explicit raw counts. A deterministic mass objective has no calibrated likelihood. |
| How to integrate compact components? | An analytic Gaussian pixel integral follows the bivariate reduction in [Komelj (2023)](https://arxiv.org/abs/2312.00011). Use conditional integration for faint Gaussian tails. Integrate radial cumulative flux over signed sectors at steep gradients, including the angular area factor for non-elliptical contours. Numerical radial moments and pixel values have independent limiting-law and quadrature tests. |
| Which optimizer? | Separable least squares follows the principle in [Golub & Pereyra (2003)](https://doi.org/10.1088/0266-5611/19/2/201). Eliminate the bounded linear amplitudes and sky at each geometry. Use joint bounded nonlinear least squares for other objectives or a direct comparison. Expose the active bounds because the projected residual is only piecewise smooth. |
| What is shared between filters? | [Häußler et al. (2022)](https://arxiv.org/abs/2204.05907) examine fitting structural components at multiple wavelengths. Start with one common geometry and independent fluxes. Fit filters separately to test the effect of a colour gradient. |
| Which uncertainties are affordable? | [Pasha & Miller (2023)](https://arxiv.org/abs/2306.05454) explore automatic differentiation, Hamiltonian sampling and variational inference. A differentiable second implementation of the rendering and active-set steps risks inconsistent models. Use a full local Jacobian and repeated recovery. Preserve an explicit solver interface for experiments. |
| Can a trained estimator replace the fit? | [Sarkar et al. (2026)](https://arxiv.org/abs/2610.32913) illustrate the scale attainable with learned multiband inference. The current inputs span distinct mass, noise and calibration regimes without a representative training population. Keep the forward model inspectable. [Tang et al. (2025)](https://arxiv.org/abs/2506.18351) motivate changing depth in controlled recovery experiments. |

## Consequences

The default implementation adds no dependency or graph type. Cache two recent
geometries per component for finite differences. Large simultaneous fits still
require a dense pixel-by-parameter Jacobian and one map per component and band.
A signed recipe with detector fields includes their portable encodings. Keep
large observational inputs in the appropriate data store.

Automatic differentiation, a posterior sampler, learned priors, arbitrary
wavelength evolution, spatially varying PSFs and correlated detector noise
are outside this decision. A local covariance can fail at boundaries and
miss additional modes. Unmodelled structure, background, PSF and projection
changes require separate fits. Changes to these conventions, the response,
sampling or likelihood require version review and new measurements. Preserve
existing pinned results.

See the [guide](../photometric_decomposition.md), [profile tests](../../tests/test_photometry_profiles.py),
[graph tests](../../tests/test_photometry_workflow.py) and [benchmark](../../benchmarks/compare/photometric_decomposition.py).
