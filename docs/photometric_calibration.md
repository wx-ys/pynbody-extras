# Calibrate a projected component search

[简体中文](photometric_calibration.zh-CN.md) · [Fit and render](photometric_decomposition.md) · [Example](../examples/photometric_calibration.py) · [Validation](../benchmarks/photometric_validation.md) · [ADR-091](adr/0091-photometric-calibration.md)

An extra light component can absorb noise, a sky error or an omitted
structure. At zero flux its centre and shape may have no meaning.
A nominal likelihood-ratio cutoff can fail at this boundary, as discussed
by [Protassov et al. (2002)](https://arxiv.org/abs/astro-ph/0201547).
Estimate how often the **entire search** detects the component in its absence
and how often it recovers a specified injection.

## Compare and calibrate

Run from the repository root. The small example illustrates the interface.
It fixes geometry, tests two bar angles and uses a masked, correlated
Gaussian image. Increase both sample sizes for a scientific measurement.

```sh
uv run --no-sync python examples/photometric_calibration.py --figure calibration.png
```

```python
from examples.photometric_calibration import scene, search
from pynbodyext.imaging.photometry import bootstrap, calibrate, compare

image, control, injected, detector = scene()
models, options = search()
report = calibrate(
    image, models, options=options, null=control, alternative=injected,
    train=39, draws=24, alpha=0.10, seed=683, level=0.90, **detector,
)
print(compare(report.fits["null"], report.fits["bar72"]))
print(report.observed.winner, report.decision, report.p_bounds)
print(report.training_failures, len(report.training), report.threshold_bounds)
print(report.fpr, report.completeness, report.false_negative_rate)
print(report.alternative.parameters["bar72"]["bar.flux"])
```

`compare(a, b)` reports candidate minus reference on the same measurement.
`calibrate` uses the largest **improvement** over the reference, so the sign
is reversed. Here the winning score is the better of the 25° and 72° fits.
`winner` names the best competitor even if its gain is too small. Use
`decision` to distinguish `detected`, `not_detected` and `inconclusive`.
In the example 3/24 held-out controls and 24/24 injections crossed the
threshold. The latter corresponds to a 95% interval of about 0.86–1.00.
Inspect residual structure and the fraction assigned to the injected
template too. A high detection rate can coexist with biased light fractions.

If the host profile is also selected from the data, include **all** its
choices on both sides. For example, let `models` contain `disk`,
`broken`, `disk_bar` and `broken_bar` and pass
`reference=("disk", "broken")` to `calibrate` or `PhotometricCalibration`.
Every search refits all four. For the score the gain is the smallest
no-bar score minus the smallest with-bar score. Each draw records
`reference` and `winner` separately. Ties use the first label in lexical
order. A custom gain must preserve the ranking for any baseline, as a
difference in loss does. The first reference label anchors the comparison
within the reference group. Its winner anchors the alternatives.
A missing reference fit prevents a fitted-null simulation. A missing
alternative still allows a fitted null but leaves the decision open.

For a conditional analysis with a fitted null, omit both input populations.

```python
conditional = calibrate(image, models, options=options, **detector)
print(conditional.null_source, conditional.decision, conditional.fpr)
```

This variant estimates a conditional false-positive rate. Without an
injection `completeness` and `false_negative_rate` are `None`. The default
199 training and 100 held-out controls can be expensive with free geometry.
For example, use `{"null": "bulge+disk", "bar": "bulge+disk+bar"}` with
`starts=3` and no fixed geometry to repeat the preset's moment estimates,
angle scan, all starts, nonlinear optimization, bounded linear fits, diagnostic
flags, acceptance tests and selection among all candidates.

## Choose a population and a search

| Input | What the calculation does |
| --- | --- |
| No `null` | Generate from the fitted reference mean, including its PSF and sky. A failed or rejected reference makes that mean unavailable. |
| `null=control` | Use a true noiseless detector expectation without the tested component. A band mapping shares the geometry. |
| `alternative=Injection(mean, truth)` | Generate from the full injected detector mean. Truth is optional when only detection rates matter, in which case pass the mean directly. |
| A callable as a source | Call `recipe(rng)` independently per draw to vary the host, depth, orientation or mismatch. Return a detector mean or `Injection`. |
| A sequence as a source | Use already realized images or `Injection` objects exactly as supplied, without adding noise. For a single null sequence reserve the first `train` entries for training and the next `draws` for validation. |
| `validation_null=other` | Hold the training threshold fixed and test an independent control population, for example a different depth or an unmodelled host. |

Keep training and test objects independent. Separate galaxies before
constructing crops, projections or repeated observations of each one.
For realized controls the code rejects reuse of the same detector array
in training and the observation or either test arm, even inside a band
mapping. This identity check cannot recognize copies, overlapping views or
related targets. A noiseless mean can be reused with independent draws.
The default plug-in null conditions on estimated nuisance parameters. Its rank can be
approximate even if the fitted family is correct. Use true nulls, external
controls or nuisance grids to measure transfer. A comparison of different
sky or PSF assumptions requires a fresh analysis with the corresponding
detector settings.

The common settings specify the detector. Use `options[label]` for
`fixed`, `bounds`, `ties`, `shared_center`, `sky`, `starts`, optimizer `seed`,
`max_nfev`, `profiles` and `backend`. Each candidate is initialized anew on
each image. Keep any geometry grid, alternate profiles and quality cuts
in the search. Do not freeze the winner chosen on the measured image.
For example, remove the disk from a bulge plus disk model to test for a
disk. Test a ring by adding a named `{"profile": "ring"}` to a common host.
A joint search over a bar and a ring calibrates evidence for *either*
component. A separate claim about each component needs its own controls
and a multiplicity plan.

One complete search uses a fixed `fit_seed` unless a candidate overrides
it. `seed` controls independent streams for trial populations and noise.
Defaults draw Gaussian noise from the specified variance or covariance,
or Poisson counts from a nonnegative expectation. A custom `noise(mean, rng)`
returns a complete observation on the same grid in the same units. Include
the sky once. Preserve all originally valid pixels. The original mask
and invalid pixels remain excluded. `recover` accepts the same model options
and simulator when individual `PhotometricFit` objects are useful.

Advanced callers can combine their own recipes with any supported optimizer.
This example adds a distribution of possible bar strengths and measures the
gain in BIC. It uses the input variables from the first code block.

```python
from pynbodyext.imaging.photometry import Injection

def population(rng):
    scale = rng.uniform(0.2, 1.2)
    mean = control.with_data(control.data + scale * (injected.image.data - control.data))
    return Injection(mean, {"bar.flux": scale * injected.truth["bar.flux"]})

def gain(reference, candidate):
    return -compare(reference, candidate)["delta_bic"]

trial = calibrate(
    image, models, options=options, null=control, alternative=population,
    statistic=gain, accept=lambda result: "failed_start" not in result.flags,
    train=39, draws=24, seed=700, alpha=0.10, **detector,
)
```

Named statistics are `score`, `aic`, `aicc` and `bic`. The built-ins treat
score differences within 32 double-precision epsilons times the larger
score as zero before penalizing extra parameters. This avoids detecting
summation roundoff at zero flux. A callable statistic receives both
converged fits and returns a finite, larger-is-better number. Specify one
when supplying a common custom objective. Comparing unrelated stored
custom objectives remains unsupported. For a direct optimizer, use the
[fit callback contract](photometric_decomposition.md). Callbacks should be
deterministic given their inputs and safe for concurrent use if `workers`
exceeds one. Set BLAS and OpenMP thread counts before importing numerical
libraries. The default runs one draw at a time.

## Interpret failures and thresholds

The default accepts a converged fit if at least one start succeeds. Inspect
`draw.failed_starts`, `draw.flags`, `draw.failed` and the measured
`fit.trials`. A failed numerical start carries a message. Invalid model
definitions, units and solver outputs raise errors. A failed or rejected
required candidate, or a nonfinite or unavailable statistic, leaves a
search without a score. Training records have no decision.
If numerical differentiation or the singular value decomposition fails
after fitting, `uncertainty_unavailable` preserves the measured score
but withholds free parameter intervals. Pass an `accept` rule excluding
that flag to require curvature for a decision.

For `N` training searches and target `alpha` let
`k = N + 1 − floor(alpha × (N + 1))`. With complete training, detect only
when the observed improvement exceeds the kth smallest training value.
The equivalent upper-tail rank is `(1 + count(training ≥ observed)) / (N + 1)`.
This finite-sample calibration requires exchangeability with the controls.
If `alpha < 1 / (N + 1)` the experiment cannot resolve the target. For
`alpha=0.05` at least 19 draws are necessary, and at that minimum the
cutoff is the sample maximum. Use many more draws to estimate a tail.

For `m` missing scores, `threshold_bounds` uses ranks `k − m` and `k` among
the observed values. Out-of-range ranks give open ends. Above the upper
end a detection is certain, at or below the lower end it is excluded,
and in between the answer is inconclusive. `threshold` is the finite upper
end or `None`. `p_bounds` includes the same missing assignments. The
binomial order-statistic interval `threshold_ci` quantifies another source
of variation, the finite training sample. A new calibration can yield a
different cutoff.

Each `Rate` includes `detected`, `not_detected`, `inconclusive` and `total`.
For `false_negative_rate` the counted event is a missed injection. For
parameter coverage it is an interval containing the projected truth.

| Field | Denominator and interpretation |
| --- | --- |
| `rate`, `decided_ci` | Fraction and exact binomial interval among decisions. The fraction is `None` if there were none. |
| `bounds` | Empirical fraction on **all** draws with unresolved events assigned first to no and then to yes. |
| `ci` | Exact binomial endpoints at those two extreme counts, accounting for finite validation size at the learned threshold. |

These binomial intervals assume independent, identically distributed test
draws within each arm. Report results separately for different depths,
inclinations or populations. Repeated views of one object are dependent.
A single run gives no survey-wide error guarantee.

## Check parameter intervals

```python
refits = bootstrap(
    image, models["bar72"], draws=99, level=0.90, seed=742,
    **options["bar72"], **detector,
)
fraction = refits.intervals["Bar/T"]
print(fraction.interval, fraction.n, fraction.total, refits.failed)
print(fraction.core, fraction.envelope, fraction.contains(injected.truth["Bar/T"]))
```

This refits the **predeclared** 72° model to each new observation drawn
from its fitted detector mean. A percentile interval conditions on the
chosen family, nuisance estimates and noise prescription. It excludes
uncertainty from earlier model selection. Its bias measures the displacement
of the refits from the fitted value. `interval` uses finite, identifiable
draws. `core` and `envelope` are the intersection and outer bounds of the
intervals over all assignments to missing draws. `contains(truth)` returns
`True`, `False` or `None` when coverage cannot be settled. Unwrap an angle
around the estimate before checking containment. Standard ellipses repeat
after 180°, an odd harmonic can require 360°.

For an external truth check, `report.alternative.parameters[model][field]`
reports the number of estimable fits, number with supplied truth, bias,
RMSE and coverage of **local Gaussian errors** at `level`. It includes
nonwinning candidates. Undefined errors and zero formal errors of fixed
parameters leave coverage unresolved. As a conservative rule, bias and
bootstrap summaries omit band ratios when any contributing flux is
unidentified. Aperture ratios also require identifiable shapes. A repeatable
split of coincident templates can otherwise look exact. Inspect the
component flags on the measured fit. A free flux at zero, an unidentified
orientation or a competing mode can invalidate both a symmetric local
error and a percentile interval. Validate bootstrap coverage in an outer
set of injections as in the [interval experiment](../benchmarks/compare/photometric_intervals.py).
Restart scatter measures optimizer stability. Posterior sampling would need
priors, a likelihood and evidence of sampling across competing modes.

Supply truths only for quantities defined on the fitted projection.
`bar.flux` is the extrapolated projected component flux. `Bar/T` uses the
total fitted light, while `aperture.Bar/T` refers to the specified aperture.
Band suffixes such as `disk.flux@r` use the band's units. Intrinsic 3-D
shape, a projected light pattern, an analytic component and
[kinematic membership](stellar_decomposition.md) answer different questions.

## Use a fixed correlated Gaussian likelihood

Pass **one** of `variance`, `covariance` or `noise_power` in squared image
units. A scalar or image of variances retains the independent likelihood.
The default objective becomes Gaussian for all three inputs. Existing
linear, asinh, raw Poisson and direct residual objectives remain available.
Count likelihoods require raw independent counts.

- For a small image with `P` total pixels, `covariance=C` has shape `(P,P)`
  in row-major order. With `idx = np.flatnonzero(valid)` the fit selects
  `C[np.ix_(idx, idx)]`, then applies the inverse Cholesky factor. The selected
  marginal must be finite, symmetric and positive definite. Limit it to
  2,048 valid pixels. Never allocate a large dense detector matrix by default.
- For stationary **periodic** noise, `noise_power` has the full image shape
  in unshifted FFT order. Supply finite, positive, even eigenvalues. A
  constant `s**2` gives independent pixels of standard deviation `s`.
  A power spectrum measured on a different footprint needs its own window
  and boundary treatment. The PSF still uses linear convolution with
  exterior source pixels.
- The FFT path solves for the minimum-quadratic completion of missing
  pixels or factors the small valid marginal. Zero filling alone conditions
  on the holes. Either the valid or the missing set must contain at most
  2,048 pixels. Larger mixed masks are rejected. The [block identities](adr/0091-photometric-calibration.md)
  also give the valid-pixel log determinant. Only valid pixels count
  towards degrees of freedom.
- The same fixed whitening acts on data after subtracting known terms,
  every template, sky column and residual. `band.noise` records the
  method, digest, log determinant and a deterministic solve probe error.
  The FFT path also records `spectral_condition` and `refined`. A masked
  solve with spectral condition above about 6.7 × 10⁷ takes one extra
  projection to reduce roundoff. Check the [conditioning experiment](../benchmarks/photometric_validation.md)
  before interpreting small changes in score on an ill-conditioned grid.
  Check the residual correlation structure separately. A small numerical
  probe error cannot validate the noise model.

Use mappings per band for different PSFs and covariances. Bands are
independent given their common geometry. A model-dependent covariance
requires recomputing the likelihood normalization including the log
determinant. This implementation accepts fixed covariance only.

## Replay in a Study

For three image calculations on a common detector, bind the calibration to
a named `Pipeline`. In this example the inputs are projected stellar masses
per pixel with the same axes and two-angle search as above. Set `variance`
in the corresponding squared units. Bind your actual `observed_job`,
`null_job` and `injected_job` before running on registered objects.

```python
from pynbodyext.calculate import PhotometricCalibration, Pipeline

job = PhotometricCalibration(
    models, options=options, settings={"kind": "mass", "variance": variance},
    train=199, draws=100, seed=157,
)(Pipeline({"observed": observed_job, "null": null_job, "alternative": injected_job}))
table = db.study(objects=objects, calculations={"search": job}).run()
value = table.cell(objects[0], "search").value
print(value["fpr"], value["fits"]["bar72"].summary())
```

Omit `null` for the fitted approximation. Add `validation_null` for a
separate test population. Inputs other than `observed` are detector means.
Use named recipes in stored calculations and direct calls for callbacks.
Keep the signed inputs for recomputation. Stored fits retain diagnostic
metadata and their model images. Fits with independent noise retain the
original recipe keys and v1 band fields for the same settings. Older
readers can reuse those records. Results with covariance diagnostics
require a reader that understands the new band metadata.

`backend="projected_jacobian"` opts into a semi-analytic derivative for
linear or Gaussian variable projection, with the same constraints and
integration. The default `auto` remains unchanged. Each named backend has
a distinct recipe signature. See the [timings and accuracy checks](../benchmarks/photometric_validation.md)
before choosing one.
