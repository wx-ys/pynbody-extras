# Fit elliptical isophotes

[简体中文](isophotes.zh-CN.md) · [ImageData](../pynbodyext/imaging/README.md) · [Native build](../cpp/README.md#rebuild-and-verify)

Start with a scalar image of linear surface brightness. On a uniform grid,
flux per pixel gives the same shapes. On unequal pixels divide integrated
flux by area first. Avoid magnitude or logarithmically stretched images.
Choose an initial centre near the galaxy and a starting ring where the
brightness clearly decreases outwards. The C++ extension runs the fit.
You can read the result without the extension, Photutils or Astropy.

## Choosing the fit

For a centred image start with `fit = image.fit_isophotes()`. The first
ellipse starts at the image centre with ellipticity 0.2 and angle zero.
To draw the closest usable ring call
`fit.get_closest(25, valid_only=True).plot(ax, color="cyan")`.
An empty selection raises ValueError. Inspect `fit.stop_code` if the object
is off centre, the gradient is weak or the outer image is incomplete.

| Option | Behaviour |
| --- | --- |
| `method="auto"` | Start with the largest free harmonic. After half the iteration budget and at least the minimum iteration count, switch to damped simultaneous updates for a slow ring. |
| `method="classic"` | Keep the single-term iteration with the near-circular correction. Use for comparison with the earlier solver. |
| `method="simultaneous"` | Update all free parameters from the same fitted harmonics and gradient. |
| `sampling="polar"` | Use the polar angle and approximately pixel-sized steps by default. |
| `sampling="eccentric"` | Sample uniformly in eccentric anomaly E at (a cos E, b sin E) before rotation. Useful on flattened sources. This changes the harmonic basis, including the reported third and fourth orders. |

For example, `image.fit_isophotes(method="simultaneous", sampling="eccentric")`
uses both alternatives. The requested `method` and `sampling` stay on rows,
slices and stored profiles. Compare harmonic coefficients in the same basis.
All methods use the same stopping criterion and respect the iteration limit.

## Choosing the number of threads

```python
fit = image.fit_isophotes()           # Choose automatically
serial = image.fit_isophotes(threads=1)
limited = image.fit_isophotes(threads=4)
```

Use the default `threads=0` for a single image. It keeps short profiles
serial. Free fits use up to two workers for typical profiles or four
for dense ones. Fixed geometry doubles these limits. A positive integer
sets an upper bound for this call. For
many images running concurrently, start with one worker per image.
OpenMP runtime limits such as `OMP_NUM_THREADS`, the number of rings and
the memory needed for very large rings can reduce the worker count.
Builds without OpenMP run the same fit serially.

A free fit passes the last converged geometry to the next radius on
each side of the starting ring. Two workers can process the two sides
or sample the trial ellipse and its gradient ring together. Independent
apertures, error estimates and higher harmonics can use more workers.
Fixing the geometry makes all radii independent. Choose that option
only when the measurement calls for the same ellipse shape and centre.
All thread limits retain the same samples, stopping test and pixel sums.

`ImagePlan.fit_isophotes` and `FitIsophotes` accept the same keyword.
Version 5 keeps the thread limit out of the scientific recipe. A fresh replay
uses the automatic limit unless you bind an explicit one. Check
`result.provenance.execution_limits` for the original producer's request,
including on a cache hit. A limit does not tell you how many workers ran.
To compare timings on your machine run
`uv run --no-sync python benchmarks/compare/isophote_scaling.py` in a
checkout with the native extension built. The [benchmark](../benchmarks/compare/isophote_scaling.py)
checks all columns and sample positions against a serial fit.

## Recover a rotated exponential disc

```python
import numpy as np
from pynbodyext.imaging.image import ImageData, Isophote, IsophoteList

y, x = np.indices((151, 181)) + 0.5
x, y = x - 90.2, y - 74.8
c, s = np.cos(0.55), np.sin(0.55)
r = np.hypot(c*x + s*y, (c*y - s*x) / 0.65)
image = ImageData(100 * np.exp(-r / 25))
fit = image.fit_isophotes(sma0=25, minsma=10, maxsma=60, pa=0.4)
assert isinstance(fit, IsophoteList) and isinstance(fit[0], Isophote)
good = fit[fit.valid]
np.testing.assert_allclose(good.eps, 0.35, atol=0.002)
np.testing.assert_allclose(good.pa, 0.55, atol=0.002)
radius, light, error = good.sma, good.intensity, good.intensity_err
ring = good.get_closest(25)
assert ring.sma == 25
print(ring.ellipticity, ring.ellip_err, ring.b_4, ring.b_4_err)
```

Use `image.fit_isophotes(25)` for a one-row result. Supply an increasing
vector of positive `sma` values to compare multiple maps on exactly the
same radii. The starting ring defaults to element `len(sma) // 2`.
Alternatively omit `sma` to generate a grid outward and inward from
`sma0`, multiplying or dividing by `1 + step`. With `linear=True`, add or
subtract `step`. Include rings within the closed interval from `minsma`
to `maxsma`. The default bounds are two pixel widths and half the shorter
image span. The default starting radius is ten pixel widths clipped to the
bounds. One representative pixel is the smaller of the two median bin widths.

## Inspect and plot a ring

An `IsophoteList` holds the profile in order of increasing semimajor axis.
Integer indexing and iteration give individual `Isophote` objects. The same
attributes give arrays on the profile and scalar values on a ring. Slicing
(`fit[1:4]`) and boolean selection return another profile. Every requested
radius has a row, including failures. Check `fit.valid.any()` before looking
up the nearest usable ring with `fit[fit.valid].get_closest(25)`.
An unfiltered `get_closest` includes failed fits.

To overlay the fitted ellipses on the example image, pass an explicit
Matplotlib axes to each `plot` call. A profile draws its valid rings.
A single ring returns a `Line2D` artist.

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
image.display.draw(ax=ax, cmap="gray")
fit[::4].plot(ax, color="cyan", linewidth=0.8)
line = ring.plot(ax, color="orange", linewidth=1.5)
xs, ys = ring.sampled_coordinates()
assert len(xs) == ring.n_data
ax.scatter(xs, ys, s=3, color="orange")
plt.show()
```

`ring.coordinates(n=361)` traces the ideal closed ellipse.
`ring.sampled_coordinates()` returns the actual retained sample positions,
so missing arcs and clipping can leave gaps. Both methods return x and y in
the common x-axis unit. The `plot` methods convert y back to the image's
original y-axis unit. When drawing sample points yourself, convert y too
if the axes differ.

### Coordinates and masks

- Supply distances, including both `x0` and `y0`, as bare numbers in the
  x-axis unit. Both axes must be compatible. The solver interpolates at the
  actual bin centres, even on irregular grids. Physical outputs retain units
  and use the supplied cosmological conversion context.
- Plain arrays use `[y, x]` with the first centre at (0.5, 0.5). Add 0.5
  to each zero-based Photutils centre. Alternatively pass
  `extent=(-0.5, nx-0.5, -0.5, ny-0.5)` when making ImageData.
- `eps = 1 - b/a` lies in [0, 0.95]. `pa` is in radians from +x towards
  +y modulo π. Interpret angles cautiously on nearly round rings.
  Set `fix_center`, `fix_pa` or `fix_eps` individually. Set all three
  for a prescribed geometry, for example when measuring a second band.
- `mask=True` at a pixel includes it. NumPy masked pixels, nonfinite
  values, and samples lacking all four valid interpolation neighbours
  are excluded. Use `nclip=2, sclip=3` to remove outliers in two symmetric
  passes around the sample mean. Check the effect of clipping real structure.

## Read the columns

Each radius retains a row. Select `valid` before using a measurement.
Only a converged fit supplies the next initial geometry in that direction.

| stop_code | Meaning |
| --- | --- |
| 0 | Converged fit |
| 1 | Fewer than `fflag` of the planned samples survived (default 0.7) |
| 2 | Iteration limit reached. The best attempted geometry is shown |
| 3 | Too few samples or a poorly constrained harmonic fit |
| 4 | Fixed geometry, no iterative fit |
| 5 | Unusable gradient or geometry update |

Codes 0 and 4 are valid. Unavailable measurements are NaN. Use
`fit.to_dict()` to export columns. String indexing such as `fit["eps"]`
continues to work. The following names apply to both profiles and rings.

| Columns | Meaning |
| --- | --- |
| `sma`, `x0`, `y0`, `eps`, `pa` | Semimajor axis, centre, ellipticity and position angle. `ellipticity` aliases `eps`. |
| `n_data`, `n_flag`, `n_iter` | Retained samples, rejected samples and iterations. Also available as `ndata`, `nflag`, `niter`. |
| `intens`, `rms`, `int_err` | Sample mean, sample standard deviation and standard error of the mean accounting for shared pixels. The mean and its error also have names `intensity`, `intensity_err`. |
| `int_err_fit` | Linearized error after fitting the free geometry at fixed semimajor axis. Also available as `intensity_err_fit`. |
| `grad`, `gradient_err`, `gradient_rel_err` | Outward intensity derivative per x-axis unit, propagated error of the difference of two means divided by their radial separation, and `grad_error / abs(grad)`. The error names also accept `grad_error` and `grad_r_error`. |
| `sarea`, `pix_stddev` | Photutils bilinear approximations for nominal sector area (2 square pixels) and pixel scatter (`sqrt(2) * rms`). |
| `a3`, `b3`, `a4`, `b4` | Dimensionless shape deviations. The spellings `a_3`, `b_3`, `a_4`, `b_4` also work, including the `_err` suffix. |
| `tflux_e`, `npix_e`, `tflux_c`, `npix_c` | Sum and count of finite, included pixels with centres inside the ellipse or the concentric circle of radius `sma`, including the boundary. |

The aperture sums use raw pixel values and ignore the ring's sigma clipping.
They have the image's value unit. To turn a sum of surface brightness values
into flux on uniform pixels, multiply by the pixel area. On an irregular
grid, integrate each selected pixel with its own area separately.

## Fitting and uncertainties

The default uses the [Photutils polar-angle formulation](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
of Jedrzejewski's method. It samples the ring by bilinear interpolation at
roughly one-pixel intervals and fits the first two harmonics by ordinary
least squares. The largest free amplitude usually drives one geometry
correction. The convergence tolerance is `conver * sqrt(2) * rms_residual`.
The first ring doubles `minit` up to `maxit`.

### Nearly circular rings

As a ring approaches a circle, a small change in shape can produce a large
change in position angle. When both shape parameters are free, the solver
uses both second-harmonic coefficients to update the two components
`eps * cos(2 * pa)` and `eps * sin(2 * pa)` near a circle. This avoids
dividing by a vanishing ellipticity. When the shape is poorly resolved,
the starting angle for sampling stays fixed on the detector as the major
axis turns. The convergence tolerance stays the same.

Specifically, the solver switches after three consecutive steps with
`eps < 0.01` or with both `eps < 0.05` and an axis difference of at most
half a representative pixel. Below `eps = 1e-8` it switches immediately.
Equally spaced rays in groups of four preserve the detector's rotational
symmetry. At `eps >= 0.05` the normal angular walk resumes. Each new radius
starts a fresh check. A fixed PA always preserves the prescribed direction.

Compare these two shape components across nearly round rings. An apparent
jump in `pa` alone may have little physical significance. An exact circle
has no preferred orientation. If you fix `eps=0` with `fix_eps=True`,
the supplied `pa` still sets the reference direction for the harmonics.

### Shared pixels and errors

The gradient uses a second ring 10% farther out. Retry at 20% if the
slope is unavailable or nonnegative, or if its magnitude falls to a
third of the preceding iteration's value or less and the relative error
is at least 20%. The solver checks for a reliable negative gradient during
iteration using the scatter of the two samples before the shared-pixel
correction. The final `gradient_rel_err` includes that correction, so it
can differ from the value used to decide `stop_code`.

The reported errors assume independent detector pixels with equal noise
variance before interpolation. Adjacent bilinear samples can use the same
pixel. The solver propagates each retained sample's interpolation weights
into the errors of the mean and the harmonic coefficients. The gradient
error also accounts for pixels shared between the two rings. The model
does not cover correlations from prior smoothing or variations due to
real structure in the galaxy.

- `x0_err`, `y0_err`, `ellip_err` and `pa_err` project the standard errors
  of the first two harmonics through the geometry corrections. Centre
  errors use the x-axis unit, ellipticity error is dimensionless and
  angle error is in radians. A fixed parameter has NaN error, as does
  the angle of a circle.
- After removing orders one and two, the solver fits orders three and
  four in sequence to the remaining residuals. `a3, b3, a4, b4` are sine
  and cosine coefficients divided by `sma * abs(grad)`. Positive `b4`
  indicates disky deviations, negative `b4` boxy ones.
- `a3_err`, `b3_err`, `a4_err` and `b4_err` combine the normalized
  coefficient error and the gradient contribution in quadrature. The
  residual variance estimate accounts for shared pixels and every order
  already fitted. If the residuals cannot constrain the variance or the
  fit fails, the corresponding formal errors are NaN.

### Which intensity error should I use?

Use `int_err` for a prescribed ellipse. Use `int_err_fit` to estimate
repeatability when refitting a galaxy at the same semimajor axis.
This linearizes the first and second harmonic conditions for the free
parameters, then projects the resulting mean weights back onto the
pixels. It includes the covariance of the mean and the geometry changes.
The two estimates coincide for fixed geometry. The fitted error is NaN
for failed fits, a singular response, a freely fitted exact circle or
older profiles that did not store it. Neither estimate models prior
smoothing, particle clustering or switching between distinct solutions.

### Comparison with Photutils

The [Photutils 3.2.0 implementation](https://github.com/astropy/photutils/tree/3.2.0/photutils/isophote)
is the reference for [shared-pixel errors](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#error-estimation),
sample standard deviation (`n_data - 1`) and sequential higher harmonics.
The [3.0.0 implementation](https://github.com/astropy/photutils/blob/3.0.0/photutils/isophote/isophote.py)
used a population standard deviation and fitted each higher order directly
to the sampled intensities.

Photutils 3.2 returns `orientation` and `orientation_err` as Astropy
`Quantity` objects. Convert each with `.to_value("rad")` to compare with
the bare radians in `pa` and `pa_err`. Compare orientations modulo π.
Photutils starts a free circular fit with a small nonzero ellipticity
and uses consecutive gradient errors to control outward growth. The C++
solver uses the two-component correction near a circle, limits individual
shape updates and checks each requested radius separately. It retains
failed rows. Both solvers damp reversals.

The C++ implementation supports bilinear sampling at positive radii. It
omits a central pixel at zero radius, list mutation and model image
construction. The [benchmark](../benchmarks/compare/fit_isophotes.py)
compares public workflows on identical radii and reports differences on
jointly converged rings. Only this comparison requires Photutils.

## Bind a measurement

```python
from pynbodyext.calculate import Bin1D, CalculatorBase

xy = Bin1D("x", -10, 10, 200) @ Bin1D("y", -10, 10, 200)
plan = xy["mass.sum"].image.fit_isophotes([1.0, 2.0, 3.0], sma0=2.0)
restored = CalculatorBase.from_key(plan.signature_key)
assert restored.operation == "image.fit_isophotes"
```

Run `restored(sim)` on a snapshot with positions and masses. Version 4 of
the `image.fit_isophotes` Post returns an `IsophoteList`. Reading a saved
profile preserves its original values and errors. To use the revised
solver, create a new plan and remeasure the image. For a measured
image, `image.post.fit_isophotes(sma=25)` and `FitIsophotes(25).apply(image)`
use the same implementation. The `.post` namespace takes keyword arguments.
Large masks exceed the default 128-byte
inline signature budget. To reconstruct such a plan independently, use
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`
from `pynbodyext.calculate`. The stored profile itself needs no source image.
