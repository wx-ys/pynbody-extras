# Fit elliptical isophotes

[简体中文](isophotes.zh-CN.md) · [ImageData](../pynbodyext/imaging/README.md) · [Native build](../cpp/README.md#rebuild-and-verify)

Start with a scalar image of linear surface brightness. On a uniform grid,
flux per pixel gives the same shapes. On unequal pixels divide integrated
flux by area first. Avoid magnitude or logarithmically stretched images.
Choose an initial centre near the galaxy and a starting ring where the
brightness clearly decreases outwards. The C++ extension runs the fit.
You can read the result without the extension, Photutils or Astropy.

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
| `intens`, `rms`, `int_err` | Sample mean, sample standard deviation and standard error `rms / sqrt(n_data)`. The mean and its error also have names `intensity`, `intensity_err`. |
| `grad`, `gradient_err`, `gradient_rel_err` | Outward intensity derivative per x-axis unit, propagated error of the difference of two means divided by their radial separation, and `grad_error / abs(grad)`. The error names also accept `grad_error` and `grad_r_error`. |
| `sarea`, `pix_stddev` | Photutils bilinear approximations for nominal sector area (2 square pixels) and pixel scatter (`sqrt(2) * rms`). |
| `a3`, `b3`, `a4`, `b4` | Dimensionless shape deviations. The spellings `a_3`, `b_3`, `a_4`, `b_4` also work, including the `_err` suffix. |
| `tflux_e`, `npix_e`, `tflux_c`, `npix_c` | Sum and count of finite, included pixels with centres inside the ellipse or the concentric circle of radius `sma`, including the boundary. |

The aperture sums use raw pixel values and ignore the ring's sigma clipping.
They have the image's value unit. To turn a sum of surface brightness values
into flux on uniform pixels, multiply by the pixel area. On an irregular
grid, integrate each selected pixel with its own area separately.

## Fitting and uncertainties

The solver uses the [Photutils polar-angle formulation](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
of Jedrzejewski's method. Bilinear samples at approximately one-pixel
intervals give first and second harmonics. The largest free amplitude
updates one parameter at a time. The slope uses a ring 10% farther out,
retrying at 20% if necessary. At convergence a fitted ring requires a
negative slope with relative error at most 0.5. The tolerance is
`conver * sqrt(2) * rms_residual`. The first ring doubles `minit` up to
`maxit`. After removing orders one and two, fit orders three and four
in sequence. `a3, b3, a4, b4` are sine and cosine coefficients divided by
`sma * abs(grad)`. Positive `b4` indicates disky deviations, negative
`b4` boxy ones.

The errors assume independent samples. Adjacent bilinear samples can share
pixels, so formal errors can underestimate the true uncertainty.

- `x0_err`, `y0_err`, `ellip_err` and `pa_err` project the standard errors
  of the first two harmonics through the geometry corrections. Centre
  errors use the x-axis unit, ellipticity error is dimensionless and
  angle error is in radians. A fixed parameter has NaN error, as does
  the angle of a circle.
- `a3_err`, `b3_err`, `a4_err` and `b4_err` combine the normalized
  coefficient error and the contribution from the gradient error in
  quadrature. The residual variance estimates use `n_data - 5`,
  `n_data - 7` and `n_data - 9` degrees of freedom for the joint first
  and second orders, then the third and fourth orders. Insufficient
  degrees of freedom or a failed fit leave the corresponding errors NaN.

### Comparison with Photutils

The [Photutils 3.0.0 source](https://github.com/astropy/photutils/blob/3.0.0/photutils/isophote/isophote.py)
uses a population standard deviation for `rms` and fits each higher order
directly to the sampled intensities. Here `rms` uses `n_data - 1` and each
higher order uses the preceding residuals. These choices follow the newer
[Photutils algorithm](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#deviations-from-ellipses).
Photutils 3.2 also [models shared pixels in its errors](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#error-estimation).

The implementation limits shape updates and damps reversals, keeps failed
radii and uses its own gradient checks. It supports bilinear sampling at
positive radii. It omits a central pixel at zero radius, list mutation and
model image construction. The [benchmark](../benchmarks/compare/fit_isophotes.py)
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

Run `restored(sim)` on a snapshot with positions and masses. Version 2 of
the `image.fit_isophotes` Post returns an `IsophoteList`. For a measured
image, `image.post.fit_isophotes(sma=25)` and `FitIsophotes(25).apply(image)`
use the same implementation. The `.post` namespace takes keyword arguments.
Large masks exceed the default 128-byte
inline signature budget. To reconstruct such a plan independently, use
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`
from `pynbodyext.calculate`. The stored profile itself needs no source image.
