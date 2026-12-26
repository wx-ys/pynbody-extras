# Fit elliptical isophotes

[简体中文](isophotes.zh-CN.md) · [ImageData](../pynbodyext/imaging/README.md) · [Native build](../cpp/README.md#rebuild-and-verify)

Start with a scalar image of linear surface brightness. On a uniform grid,
flux per pixel gives the same shapes. On unequal pixels divide integrated
flux by area first. Avoid magnitude or logarithmically stretched images.
The fitted centre should be near the galaxy and the starting ring should
have a clear outward decline. The C++ extension is required at evaluation.

## Recover a rotated exponential disc

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

y, x = np.indices((151, 181)) + 0.5
x, y = x - 90.2, y - 74.8
c, s = np.cos(0.55), np.sin(0.55)
r = np.hypot(c*x + s*y, (c*y - s*x) / 0.65)
image = ImageData(100 * np.exp(-r / 25))
profile = image.fit_isophotes(sma0=25, minsma=10, maxsma=60, pa=0.4)
ok = profile["valid"]
assert ok.all()
np.testing.assert_allclose(profile["eps"][ok], 0.35, atol=0.002)
np.testing.assert_allclose(profile["pa"][ok], 0.55, atol=0.002)
radius, light = profile["sma"][ok], profile["intens"][ok]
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

Codes 0 and 4 are valid. Unavailable measurements are NaN. `ndata`, `nflag`
and `niter` give retained samples, rejected samples and iterations.
`intens` is the mean of the retained intensities. `rms` is their sample
standard deviation and `int_err = rms / sqrt(ndata)`. `grad` is the
outward intensity derivative per x-axis unit. `grad_error` propagates
the two means' standard errors. The errors assume independent samples
and can underestimate uncertainty because bilinear samples share pixels.

The solver uses the [Photutils polar-angle formulation](https://docs.astropy.org/projects/photutils/en/stable/user_guide/isophote.html#geometry-corrections)
of Jedrzejewski's method. Bilinear samples at approximately one-pixel
intervals give first and second harmonics. The largest free amplitude
updates one parameter at a time. The slope uses a ring 10% farther out,
retrying at 20% if necessary. At convergence a fitted ring requires a
negative slope with relative error at most 0.5. The tolerance is
`conver * sqrt(2) * rms_residual`. The first ring doubles `minit` up to
`maxit`. After removing orders one and two, fit orders three and four
in sequence. `a3, b3, a4, b4` are sine and cosine coefficients divided by
`sma * abs(grad)`. Positive `b4` indicates disky deviations.

The implementation limits shape updates and damps reversals, keeps failed
radii and uses its own gradient checks. It provides bilinear profiles,
without aperture sums, geometry covariance estimates or a central pixel
at zero radius. The [benchmark](../benchmarks/compare/fit_isophotes.py)
compares public workflows on identical radii. Photutils also computes
additional diagnostics. Its installation is only needed for the comparison.

## Bind a measurement

```python
from pynbodyext.calculate import Bin1D, CalculatorBase

xy = Bin1D("x", -10, 10, 200) @ Bin1D("y", -10, 10, 200)
plan = xy["mass.sum"].image.fit_isophotes([1.0, 2.0, 3.0], sma0=2.0)
restored = CalculatorBase.from_key(plan.signature_key)
assert restored.operation == "image.fit_isophotes"
```

Run `restored(sim)` on a snapshot with positions and masses. For a measured
image, `image.post.fit_isophotes(sma=25)` and `FitIsophotes(25).apply(image)`
use the same implementation. The `.post` namespace takes keyword arguments.
Large masks exceed the default 128-byte
inline signature budget. To reconstruct such a plan independently, use
`calculator_from_signature(plan.to_signature(inline_array_bytes=plan.settings["mask"].nbytes))`
from `pynbodyext.calculate`. The stored profile itself needs no source image.
