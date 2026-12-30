# ADR-091 · Calibrating projected component searches

[简体中文](0091-photometric-calibration.zh-CN.md) · FEAT-0096 · Proposed for review

## Decision

Extend [ADR-084](0084-photometric-decomposition.md) in numerical imaging.
Keep the profile library, detector response, optimizer, comparison guard and
`photometric_fit_v1` reader. Add two mutually exclusive, optional Gaussian
inputs to the image and joint Posts. Omitting them retains the original
recipe key. Each band stores a small noise diagnostic record, including a
digest of the metric, instead of embedding an inverse matrix in a result.
The signed input retains the supplied response. Use the existing Post and
Pipeline contracts for a named calibration with portable summaries and
typed measured fits. Code supplied by callers stays in direct calls.

### Search and uncertainty

[Protassov et al. (2002), §§3–5](https://arxiv.org/abs/astro-ph/0201547)
explain why a source on a nonnegative boundary can invalidate a nominal
likelihood-ratio reference law. At zero bar flux the bar shape can also be
unidentified. Calibrate the maximum improvement over the entire declared
search, including initial estimates, all starts, discrete templates, equality
constraints, limits, solver budget and quality rules. A failure of any
required fit can conceal a better solution. Keep it as an unknown outcome.

If each hypothesis allows several hosts, minimize the same loss within
each group on each image. Record the selected reference separately from
the alternative. This permits a discrete nuisance search without fixing
the observed host for the controls. The fitted-null generator uses the
best observed reference only to generate a mean. Training and evaluation
repeat the reference selection. For mixed hosts report rates by input
host as well as over the full population.

Use independent seed streams for the noise and each population recipe
within training controls, held-out controls, injections and refit intervals.
Use a fixed optimizer seed for replay. The finite-sample upper tail includes
the observation and all ties, following the rank argument in
[Phipson & Smyth (2010)](https://arxiv.org/abs/1603.05766).
This requires exchangeability for a predeclared statistic. A threshold
estimated once can give a different conditional error rate on new data.
Measure that rate independently, including transfer to other populations.
A fitted null conditions on an estimated nuisance parameter. It cannot
integrate uncertainty over the null family.

Return two different sources of uncertainty. Extreme assignments of failed
comparisons bound the empirical rate. Exact equal-tailed
[binomial intervals](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm)
also account for independent test sample size. For the training quantile,
invert binomial ranks with open ends when the sample gives no finite bound.
A repeated-fit percentile interval conditions on the fitted alternative and
its observation process. [Andrews (2000)](https://doi.org/10.1111/1468-0262.00114)
describes bootstrap failure at boundaries. Check coverage on independent
injections. A posterior analysis such as
[Pasha & Miller (2023)](https://arxiv.org/abs/2306.05454) would also require
explicit priors and validation of sampling across modes. Do not assign
posterior weights to restarts.

### Known Gaussian covariance

[Tsukui et al. (2023)](https://arxiv.org/abs/2301.03579) connect a measured
noise autocorrelation, correlated simulations and image likelihoods. Treat
the covariance as fixed and supplied by the caller. Use a common linear
whitener for the design matrix, data minus fixed terms, residuals and
derivatives. Each band is independent. Include its valid covariance log
determinant in the normalized likelihood. Model-dependent covariance would
change both this term and the objective during projection and is unsupported.

For a small image extract the valid marginal and factor it by Cholesky.
For a stationary periodic field supply the full even positive FFT eigenvalues.
Let V and M denote the valid and missing pixels and Q the full precision.
Complete a vector v with m solving Q_MM m = −Q_MV v, then whiten the full
vector with the inverse square root spectrum. Block elimination gives

```text
||W(v,m)||² = vᵀ (Q_VV − Q_VM Q_MM⁻¹ Q_MV) v = vᵀ C_VV⁻¹ v
log det(C_VV) = log det(C) + log det(Q_MM).
```

Roundoff in the completion can leave components along the missing
columns B of the symmetric inverse square root of C. Above a spectral
condition number of 1/√ε (ε is the float64 machine precision), use one
additional orthogonal projection on the masked FFT path. For whitened
columns z, subtract B (Bᵀ B)⁻¹ Bᵀ z. Apply B and Bᵀ by FFT and reuse
the existing factor of Bᵀ B = Q_MM. This numerical safeguard keeps the
same likelihood and linear storage in the full pixel grid. It cannot
recover precision lost in the spectrum or log determinant.

Only V contributes independent directions. Filling M with zero and scoring
the full image would instead use Q_VV. Obtain entries of the smaller block
from FFT lags. Bound the Cholesky order at 2,048 and reject larger mixed
selections when neither block fits. The unmasked path takes linear storage.
Report a deterministic solve residual, and check the result against direct
solves, including asymmetric masks and periodic edge correlations. A small
residual tests the arithmetic for the given model. It cannot establish
stationarity, a periodic boundary or the accuracy of a supplied spectrum.

### Validation domain

Vary depth and resolution as motivated by
[Tang et al. (2025)](https://arxiv.org/abs/2506.18351), include omitted inner
structure and projections following
[Li et al. (2025)](https://arxiv.org/abs/2508.06932), and separate detector
visibility from mass structure as in the simulated images of
[Gonçalves et al. (2026)](https://arxiv.org/abs/2601.16335) and the
redshifting study of [Lyu et al. (2026)](https://arxiv.org/abs/2609.23501).
A planted projected component supplies a defined truth. A stellar snapshot
alone cannot establish the absence of a bar or identify orbit membership.
Keep public evidence reproducible from synthetic inputs.


### Optional projected derivative

Use the same bounded linear solve and nonlinear least-squares optimizer.
For a fixed active set the derivative of the normal equations for
`r = A c − b` and the fixed-amplitude derivative `G` gives

```text
dr = (I − U Uᵀ) G − U S⁻¹ Vᵀ (dAᵀ r),    A = U S Vᵀ.
```

Here the columns of the free design have been scaled to unit norm at the
evaluation point. Apply those scales to the cross term as well. Retain
the term involving the current residual even for a high-quality fit.
At active linear bounds or rank loss, difference the projected residual
with a fresh bounded solve at each perturbed point. For measurement
covariance restore the independent amplitude and sky columns and use
the full Jacobian. Propagate aperture derivatives in physical units.

The `projected_jacobian` backend integrates derivatives of well sampled
exponential and Sérsic ellipses on the forward quadrature nodes. It uses
the original detector integral on the union of both central patches and
for less regular profiles. Only the scalar derivative of the Sérsic
half-light constant needs an additional one-dimensional difference.
The analytic path requires at least two free geometry coordinates, 8,192
source cells and a shared sampling factor. Signed tangents use linear
convolution. The model keeps its support and positive-wing correction.
Reuse one padded PSF transform per distinct response within a fit. The
two-entry geometry cache remains local. Independent draws share the
fixed noise factor and use ordered, bounded submission.

Keep `auto` and the existing numerical precision unchanged. The alternate
solver name enters the recipe identity. A new native implementation is
unwarranted given the measured costs and the gains from sharing response
and differentiation work. The [acceptance experiment](../../benchmarks/photometric_validation.md)
checks maps, parameters, scores, covariance, rank and recovery separately
from the statistical validation. Both the pixel-corner stress test and
the shifted cases compare the raw outputs. Use the optimizer's signed
two-point difference for local one-sided derivatives, reversing or shortening
the step when a bound requires it. Always stepping forward can select
another side of the adaptive quadrature boundary at a symmetric centre.
