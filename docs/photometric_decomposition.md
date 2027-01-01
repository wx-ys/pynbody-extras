# Fit projected light and mass profiles

[简体中文](photometric_decomposition.zh-CN.md) · [Example](../examples/photometric_decomposition.py) · [Method choices and references](adr/0084-photometric-decomposition.md) · [Search calibration and intervals](photometric_calibration.md)

Use `fit` for a measured image and `render` for the corresponding prediction.
Start with a small set of hypotheses on identical pixels. This example draws two
overlapping components, blurs the prediction, adds a known sky and samples
Gaussian noise. The injected bulge fraction is 0.25.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import compare, fit, recover, render

detector = ImageData(np.zeros((49, 57)))
psf = gaussian_psf(fwhm=2.2)
truth = {
    "bulge": dict(profile="sersic", re=2.2, n=2.4, q=0.82, pa=11, flux=1500),
    "disk": dict(profile="exponential", h=6, q=0.58, pa=32, flux=4500),
}
expected = render(detector, truth, psf=psf, order=8, background=2.0)
data = expected.with_data(expected.data + np.random.default_rng(11).normal(0, 0.2, expected.shape))
options = dict(psf=psf, background=2.0, variance=0.2**2)
one = fit(data, "sersic", **options)
two = fit(data, "bulge+disk", starts=2, seed=4, **options)
if one.success and two.success:
    print(compare(one, two))
    print(two.ratios["B/T"], two.band.ratio_stderr["B/T"], two.flags)
```

Check `two.residual.data` alongside `two.model.data` and the individual
`two.components`. Spiral arms, dust lanes or a neighbour may drive a fit.
A photometric bar denotes a chosen projected shape. Use velocities, a potential
and particle identities for [kinematic membership](stellar_decomposition.md).

From a [stellar observation](stellar_maps.md) with the corresponding fields,
use `obs.image("total.mass").post.decompose(model="bulge+disk")`.
The same call on `total.surface_density` accounts for pixel area automatically.
Use `total.luminosity` for linear light. Fit the total map before interpreting
membership-selected images. A kinematic mass budget and an extrapolated
luminosity fraction have different selections and denominators.

## Prepare a detector

Pass a linear [ImageData](../pynbodyext/imaging/README.md) in `[y, x]` order.
The image view of a typed two-dimensional bin measurement already orients
the axes. A bare array mask uses image order. Typed masks and fields are
oriented once and checked for matching edges and units. True includes a
pixel. Nonfinite data and variance drop out. A retained variance must be positive.

A [binned mass sum](../pynbodyext/calculate/bins/README.md) leaves NaN in
empty bins by default. Those pixels do not constrain a fit. If the simulation
covers the entire pixel and the selection contains no mass there, a zero may
carry information. Set only verified empty pixels to zero, for example with
`image.with_data(np.where(known_empty, 0, image.data))`, then fit this
image. Retain masks for missing coverage and invalid measurements. Use the
same choice across candidates.

For calibrated observations, start with a tangent-plane image, pixel edges,
a matched detector PSF and the quality and variance maps. For example, `pixels`
can be a sky-subtracted flux image from a FITS file. Keep legitimate negative
values. Convert inverse variance once. This example has east to the left.

```python
ny, nx = pixels.shape
hx, hy = nx * arcsec_per_pixel / 2, ny * arcsec_per_pixel / 2
image = ImageData(pixels, extent=(hx, -hx, -hy, hy), x_units="arcsec", y_units="arcsec")
good = quality_ok & np.isfinite(ivar) & (ivar > 0)
var = np.divide(1.0, ivar, out=np.full(ivar.shape, np.nan), where=good)
fit_r = fit(image, "bulge+disk", mask=good, variance=var, psf=kernel, sky=True, starts=3)
```

Keep the calibration label and zero point with the observation. The caller
owns coordinate projection, registration, detector gain, neighbour masking
and PSF estimation. Use linear bands before colour mapping, logarithms,
magnitudes or deconvolution. A resampled coadd can have correlated errors.
Diagonal variance alone then understates some uncertainties.

| Input | Recommended settings | Interpretation |
| --- | --- | --- |
| Particle mass per pixel | `kind="mass"` for unlabelled maps | Linear residuals by default. Bright central pixels often dominate. |
| Surface mass density | `surface_brightness=True`, length axes | Pixel means. Integrated units equal the data unit times the squared common length unit. |
| Large dynamic range | `objective="asinh", softening=s` | Difference of `asinh(value/s)`, with positive `s` in image units. Report the chosen scale. |
| Independent Gaussian errors | `variance=var` | Sum of squared residuals divided by known variances. |
| Correlated Gaussian errors | `covariance=C` or `noise_power=P` | [Fixed valid-pixel covariance](photometric_calibration.md) with independent bands. |
| Raw photon or electron counts | `objective="poisson", background=expected_sky` | Nonnegative integer pixels. Include the sky in the expected mean. No variance map or surface density. |

`kind="auto"` detects mass and mass per area by dimension and treats other
images as light. Labelled mass densities require length axes. Declare
`surface_brightness=True` for other surface measurements. The default
objective is linear, or Gaussian with a supplied variance, covariance or spectrum. Choose the
Poisson likelihood explicitly for raw counts. The signed deviance residual
squares to $2[m-d+d\log(d/m)]$ for prediction $m$ and datum $d$.
Zero counts contribute $2m$. Positive counts at zero mean invalidate the fit.

## Choose and constrain components

`"sersic"`, `"disk"`, `"bulge+disk"` and `"bulge+disk+bar"` are convenient
starts. A single radial profile name is also valid. Presets share a centre.
Named dictionaries start with independent centres. Their numeric entries
initialize free parameters. Use `fixed` to pin a value, `bounds` to intersect
its domain and `ties` to identify coordinates. Ties point to the independent
name and apply to compatible quantities within a band.

```python
model = {
    "bulge": dict(profile="sersic", n=2, re=2),
    "disk": dict(profile="broken_exponential", h=6, h_outer=3, rb=12, width=1),
    "bar": dict(profile="ferrers", a=8, q=0.35, pa=70, boxiness=0.4),
    "ring": dict(profile="ring", r0=9, sigma=1.5, role="other"),
}
settings = dict(shared_center=True, fixed={"bar.alpha": 1.5},
                bounds={"bulge.n": (0.5, 6), "bar.q": (0.1, 0.65)},
                ties={"ring.pa": "disk.pa", "ring.q": "disk.q"})
```

The names `bulge`, `disk` and `bar` imply those roles. Set `role` explicitly
on any other name to include it in the corresponding numerator. Every
source, including a nucleus or a ring labelled `other`, enters the denominator.

Bare `x0`, `y0` and sizes use the x-axis unit, including when y is scaled
or reversed. A detector without edges has centres 0.5, 1.5, … . Subtract
0.5 from one-based pixel-centre coordinates on that grid, or pass
`extent=(0.5, nx+0.5, 0.5, ny+0.5)` to retain them. Use
`q=b/a` (0.01 to 1) and `pa` in degrees from positive x towards positive y.
Explicit compatible quantities such as `"500 pc"` and `"30 deg"` are converted.
To seed a component from an [isophote](isophotes.md), use a valid ring and
convert its angle from radians.

```python
ring = image.fit_isophotes([4, 6, 8], sma0=6).get_closest(6, valid_only=True)
disk = dict(profile="exponential", x0=ring.x0, y0=ring.y0, q=1-ring.eps,
            pa=float(np.degrees(ring.pa)))
result = fit(image, {"disk": disk}, mask=good, variance=var, psf=kernel)
```

Only the optional isophote step needs the native extension. `background`
adds a known finite scalar or registered map after blurring. `sky=True`
fits an additional constant, constrained nonnegative for counts.
`sky="plane"` adds slopes `sky.dx` and `sky.dy` about the midpoint of
the outer pixel centres, in data units per common axis unit. Counts allow
a constant sky only.

## Surface laws and sampling

Rotate offsets through `pa` to the major axis and divide the minor coordinate
by `q`. In this plane define the radius by the usual Euclidean norm. With
`boxiness=c` fit the generalized norm of order $p=2+c$ between 1 and 8.
Positive values square the contours. Negative values sharpen the axes.
An optional fixed `fourier=[(m, amplitude, phase_degrees), ...]` multiplies
this radius by $1+\sum_m A_m\cos[m(\theta-\phi_m)]$. The polar angle uses the
scaled coordinates. Use orders 1 through 64 with $\sum|A_m|<0.95$.

| `profile` | Radial shape up to normalization |
| --- | --- |
| `sersic` | $\exp[-b_n(r/r_e)^{1/n}]$. `re` encloses half the total in similar contours. $b_n$ solves $P(2n,b_n)=1/2$. |
| `exponential` | $\exp(-r/h)$. `h` is the disk scale length. |
| `broken_exponential` | $\exp(-r/h)[1+\exp((r-r_b)/w)]^{w(1/h-1/h_o)}$. `rb` is the break, `width` is $w$, `h_outer` is $h_o$. |
| `core_sersic` | $[1+(r_b/r)^\alpha]^{\gamma/\alpha}\exp[-b_n((r^\alpha+r_b^\alpha)/r_e^\alpha)^{1/(\alpha n)}]$. `re` and `n` describe the outer extrapolation. `gamma` is the inner slope, `alpha` sets transition sharpness. |
| `ferrers`, `lens` | $[\max(0,1-(r/a)^2)]^\alpha$. `a` is the edge. The lens fixes the power to one. |
| `gaussian`, `ring` | $\exp[-(r-r_0)^2/(2\sigma^2)]$, with `sigma` the radial width. A Gaussian fixes `r0` to zero. |
| `point` | Deposit flux bilinearly at the subpixel centre and apply the detector kernel. There is no intrinsic shape parameter. |

A unit-flux elliptical law $I(r)$ divides by $2\pi q\int_0^\infty rI(r)\,dr$.
For deformed contours replace $2\pi$ by twice the unit contour area in
the scaled plane. Finite fields retain their lost light. The fitting domain
uses positive sizes from 0.02 times the smallest pixel width to ten times
the short field span. `n` ranges from 0.2 to 12, core `gamma` from 0 to 1.9,
core `alpha` from 0.3 to 30 and Ferrers `alpha` from 0.05 to 12.

Use `order=2` initially and repeat at higher order (up to 16) for convergence.
Ordinary Gaussians use a conditional integral with shared boundary
probabilities on well-resolved axes. On coarse grids use corner probabilities
with a conditional integral in the faint wings where subtraction can erase
signal. Steep sources use
signed angular sectors at the pixel edges. For a distorted radius
$r'=w(\theta)r$, the cumulative flux along a ray is proportional to
$F(wr)/w^2$. Adaptive angular integration includes the change of area.
Other pixels use tensor quadrature with refinement near cores, rings and
narrow axes. Broken and core laws use the same log-radius integral for
normalization and enclosed flux. Custom laws use graded triangles at the
centre. Extreme harmonics and rapidly varying radial laws can exhaust the
local quadrature budget. Check them against a finer detector and independent
aperture integrals.

Supply a nonnegative odd-sized kernel in detector pixel order. It is
normalized once per band. Convolution requires uniform spacing within
each axis. Point interpolation approximates subpixel shifts of a sampled
response.

For a narrow or undersampled response, supply a genuinely finer kernel.
For example, a Gaussian PSF with detector FWHM 1.25 pixels can be sampled
four times per axis with `psf=gaussian_psf(fwhm=5), psf_oversample=4`.
This allocates a fine grid over the full padded image, integrates the source,
convolves, then sums each 4 by 4 block. A density uses the original pixel area.
Background, masks and variance live on the detector. For joint fits use, for
example, `psf_oversample={"g": 4, "i": 1}` with matching kernels. Templates
are shared only at the same sampling. Cost grows with the fine-grid area.
Keep the original sampling with an effective response that already includes
detector pixel integration. Interpolating a measured coarse kernel cannot
restore missing information. Spatial variation needs separate treatment.

Increasing `order` refines the **source integral**. It cannot improve the PSF
sampling. Test sensitivity by supplying independently calibrated responses
and comparing recovered parameters. `compare` requires matching responses.

For the nonnegative detector model, the PSF operation checks overlap and
directly sums faint samples susceptible to FFT cancellation. This keeps
nonzero tails distinct from pixels outside finite support. It cannot recover
values below the floating-point range.

## Inspect uncertainty and compare models

- `two.names` orders independent parameters in `covariance` and `correlation`.
  `params` and `stderr` include aliases. Fixed coordinates have zero error.
  The full Jacobian restores all projected fluxes. Counts use expected Fisher
  curvature. Linear and asinh fits estimate a local residual scale.
- Check `success`, `flags`, `rank`, `condition`, `unidentified`, `at_bound` and
  `band.component_flags`. Singular fits suppress covariance. Bound-active
  parameters and failed fits have unavailable errors. `weak_flux` means a
  likelihood-fit amplitude below twice its local standard error.
- `band.coverage` measures the fraction of each unit source falling on
  valid pixels, including PSF losses. `edge_outside_frame` means that at
  least one intrinsic tip of a break, ring or truncation along its nominal
  major axis lies off the detector. A round, extended Ferrers component
  can take the place of a disk. Check its geometry and try explicit bounds.
- `trials` keeps all starts and their extrapolated `ratios`. The best
  converged score wins when available. `start_scatter` gives the sample
  standard deviation over converged, defined values, including ratios.
  A shared position angle wraps over a full turn if any member has an
  odd harmonic. The three-component preset tests eight initial bar angles.
  Neither the scatter nor a linearized covariance describes a multimodal posterior.
- `band.flux` and `ratios` extrapolate each source. `aperture_flux` and
  `aperture_ratios` measure the blurred model over `aperture` (default full
  image, including masked pixels). To exclude masked pixels here too, pass
  the same Boolean selection twice. `aperture_ratio_stderr` propagates the
  dependence on geometry. Undefined fractions and errors are NaN.
- `compare(a,b)` reports candidate minus reference. It checks data, valid
  pixels, response, units, known background, integration order and objective.
  Gaussian and Poisson fits report log likelihood, AIC and BIC, counting
  each independent amplitude and sky coefficient. For $n$ included pixels
  across the bands and $k$ free parameters, `aicc` adds
  $2k(k+1)/(n-k-1)$ to AIC when $n>k+1$. Otherwise it is `None`.
  `delta_aicc` requires both corrections to be defined. This conventional
  regression adjustment is heuristic for nonlinear and count models.
  Boundaries, singularities and correlated pixels can invalidate model
  rankings. For mass maps, reserve spatial blocks with `mask` and check
  predictions on withheld pixels.

When the detector supplies rates or digitized values, establish the exposure,
gain, pedestal and sky convention before choosing a likelihood. Supply an
integer count image only when that is the actual measured quantity.
Rounding a resampled flux map does not produce independent counts.
For significant read noise use a calibrated variance in the well-exposed
regime or supply an appropriate direct residual function.

For a detection claim use [calibration with independent tests](photometric_calibration.md).
Repeat the whole search on each control and injection. Conditional refit
intervals are available from `bootstrap`. For an optional faster projected
Jacobian use `backend="projected_jacobian"` and check the
[accuracy and timing evidence](../benchmarks/photometric_validation.md).

## Joint bands, storage and experiments

`fit({"g": g, "i": i}, "bulge+disk", psf=kernels, variance=variances)`
also accepts a `MultibandImage`. Supply common settings or mappings with every
band name. Use an initial `flux={"g": 1200, "i": 2400}` or constrain the
individual `bulge.flux@g` and `bulge.flux@i`. The first band in alphabetical
order sets the common length unit. All bands must have the same physical
pixel edges. Inspect `result.bands["i"]` and use `result.summary()` for a
catalogue row. If a parameter name collides with a diagnostic column,
`summary()` raises `ValueError`. Read `result.params` and `result.bands`
separately to keep both values. Shared geometry can bias the result when the morphology
changes with wavelength.

```python
from pynbodyext.calculate import Bin1D, CalculatorBase, JointPhotometry, Pipeline, ValueCodec

grid = Bin1D("x", -12, 12, 64) @ Bin1D("y", -12, 12, 64)
mass = grid["mass.sum"].image
job = mass.decompose("bulge+disk", kind="mass", starts=2, seed=4)
replayed = CalculatorBase.from_key(job.signature_key)
bands = Pipeline({"g": grid["g_flux.sum"].image, "i": grid["i_flux.sum"].image})
joint = JointPhotometry("bulge+disk")(bands)
codec = ValueCodec(portable_only=True)
restored = codec.decode(codec.encode(two))
```

Run the mass calculation on selected stars in the desired projection.
The named pipeline assumes two linear luminosity fields. On an existing
image call `image.post.decompose(model="disk")`. With registered objects use
`table = db.study(objects=objects, calculations={"structure": job}).run()` and
read `table.cell(obj, "structure").value.summary()`. See the
[stored study test](../tests/test_photometry_workflow.py). Use `restored.render()`
or `joint_result.render("i")` to recompute the prediction without refitting.
The method uses the shared reference geometry and the selected band's
amplitudes, PSF and sky. It returns the original axes and pixel units of
that band even when registered grids use different length units. Supply
the original `profiles` for custom laws.

In direct calls, `Profile(radial, parameters, moment)` defines a nonnegative
radial law and its first radial moment. Supply it in `profiles`. A callable
objective returns one residual per valid pixel from `(model, data)`.
A callable backend accepts `(residual, x0, bounds=..., max_nfev=...)` in
scaled free coordinates and returns `x`, `success`, `message` and `nfev`.
Free centres are relative to the detector midpoint during optimization.
Stored parameters, trial values and bounds use the original coordinates.
Use named settings for portable recipes. Custom code stays in the caller.

For example, a power-law wing has finite flux for $\beta>1$. Its analytic
radial moment avoids integrating to infinity at every trial.

```python
from pynbodyext.imaging.photometry import Profile

wing = Profile(
    radial=lambda r, h, beta: (1 + (r / h) ** 2) ** (-beta),
    parameters={"h": (2.0, 0.1, 10.0), "beta": (2.5, 1.1, 6.0)},
    moment=lambda h, beta: h**2 / (2 * (beta - 1)),
)
profiles = {"power_wing": wing}
source = {"nucleus": {"profile": "power_wing", "q": 0.8, "pa": 22, "flux": 1000}}
custom_image = render(detector, source, psf=psf, profiles=profiles)
custom_fit = fit(custom_image, source, psf=psf, profiles=profiles, variance=1)
```

`recover(expected, {"one": "disk", "two": "bulge+disk"}, draws=16, seed=7, **options)`
yields paired fits to the same noisy pixels. `expected` already includes
sky and PSF. Use a fitted total model for a conditional parametric bootstrap.
Repeat with different projections, PSFs, depths and excluded components.
Keep failed draws in the denominator.

To measure a point-source selection bias, make two predictions of the same
resolved host, one with a known central point source. Use the same seed and
noise scale for both Gaussian recovery runs. Subtract the fitted point flux
in each control from that in its paired injection. Compare this difference
with the injected flux. Repeat with the known host supplied as a background
map and only a point source to fit. A free bulge can absorb a compact signal.
A fixed-host control isolates the measurement from this degeneracy.

The `--sampling` experiment fits the centroid and flux of one isolated
point source at 25 subpixel positions. It integrates a shifted continuous
Gaussian independently to form noiseless detector pixels. With FWHM 1.25
pixels the median absolute fractional flux error dropped from 15.32% to
0.36% between native and eightfold kernel sampling in a reference run.
At FWHM 2.5 pixels the corresponding values were 6.56% and 0.12%.
Noise, background, host structure and PSF uncertainty can dominate this
interpolation error in observations.

Run the [benchmark](../benchmarks/compare/photometric_decomposition.py)
with `--size 64 --repeats 3 --draws 16` for solver timing, traced memory,
an integration check and 16 recovery conditions. In a reference run the
128 injections with B/T 0.25 all favoured the extended model by BIC.
Of 128 pure disks, 119 yielded two converged fits and all 119 favoured
the single disk. Nine comparisons failed. Counting all unresolved cases
at either extreme gives 0–9 selections in 128 (0–7.03%). This range excludes
finite-sample uncertainty. The experiment fixes disk
orientation, flattening and centre. At `q=0.82`, FWHM 3.2 pixels and
noise 1.6 per pixel, the recovered 16th to 84th percentiles for B/T 0.25
spanned 0.19 to 0.44. This controlled experiment cannot establish component
identity in a survey or a simulation.
