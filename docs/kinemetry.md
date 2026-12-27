# Fit velocity ellipses with Kinemetry

[简体中文](kinemetry.zh-CN.md) · [ImageData](../pynbodyext/imaging/README.md) · [Build the extension](../cpp/README.md#rebuild-and-verify) · [Decision](adr/0072-velocity-rings.md)

Use a two-dimensional map of **mean line-of-sight velocity** with positive
values for recession. Kinemetry measures the receding direction and the
shape and harmonics of each ring independently. The PA from
`ProjectedKinematics` describes the undirected velocity gradient inside
an entire aperture. A reversal can leave that axis unchanged.

## Start with a sampled IFU map

The following example generates a velocity map with a known systemic
velocity and an inclined rotating component. Replace the three arrays
`velocity`, `error` and `good` with registered IFU arrays in (row, column)
order. Keep missing pixels masked. A list of irregular sky positions
needs gridding before this step.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

y, x = np.indices((101, 121)) - np.array([50, 60])[:, None, None]
x, y = x / 4, y / 4
velocity = 35 + 160 * x / np.sqrt(1 + x**2 + (y / 0.65)**2)
error = np.full_like(velocity, 3.0)
good = np.isfinite(velocity) & (error > 0)
good[22:25, 55:62] = False

image = ImageData(
    velocity, units="km/s",
    extent=(-15.125, 15.125, -12.625, 12.625),
    x_units="arcsec", y_units="arcsec",
)
fit = image.kinemetry([2.5, 4, 6, 8, 10], mask=good, error=error, min_k1=10)
usable = fit.valid & ~fit.q_at_bound
for ring in fit[usable]:
    print(ring.sma, ring.pa_deg, ring.q, ring.k1, ring.k5_over_k1)
```

- Extents specify **pixel edges**. Without edges the first pixel centre is
  (0.5, 0.5). Use increasing `x_edges` and `y_edges` for uneven pixels.
  A uniform display axis can be reversed with `extent`. Resolve the WCS
  into orthogonal axes in compatible units before fitting.
- The fixed centre defaults to the image midpoint. Give `x0`, `y0` and
  bare `sma` in the common **x-axis unit**. A single SimArray of radii
  can carry compatible units. Omit `sma` to sample
  `(j + 1.1**j) * pixel` from j = 1 to half the shorter span, using the
  smaller median pixel width. Choose resolved radii for the instrument.
- A true mask entry **includes** a pixel. Invert a bad-pixel mask first.
  A typed bin array is oriented by its axes. Align secondary maps to the
  same grid before use. A nonfinite velocity or a missing, nonpositive
  or nonfinite error in any of four bilinear neighbours rejects the sample.
  Omit `error` for an unweighted fit. Supply one-sigma uncertainties on
  mean velocity. The measured stellar dispersion is a different quantity.

For a [MaNGA DAP MAPS file](https://sdss-mangadap.readthedocs.io/en/latest/datamodel.html),
use `STELLAR_VEL` and convert the positive entries of `STELLAR_VEL_IVAR`
to standard deviations with `1 / np.sqrt(ivar)`. A conservative selection
uses `STELLAR_VEL_MASK == 0` and positive inverse variance. Inspect the
global quality flags too. Use `SPX_SKYCOO` to check scale, orientation
and offset from the galaxy centre. For repeated stellar measurements pass
`error_bins=hdus["BINID"].data[1]` with `error`. Each nonnegative label
represents one independent error source. Use −1 outside the footprint.
Labels do not rebin the map. Angular sample count can exceed the number
of independent bins.

## Start with particles

Select and centre the tracer and set the viewing frame first. For x and y
bins the projection uses vz. Subtract bulk motion before interpreting
cumulative spin. A fitted A0 does not alter the velocity map used by
`ProjectedKinematics`.

```python
import numpy as np
from pynbodyext.calculate import Bin1D, Pipeline, ProjectionImage
from pynbodyext.properties import ProjectedKinematics

sky = Bin1D("x", -16, 16, 128) @ Bin1D("y", -16, 16, 128)
radii = np.arange(1.0, 14.1, 0.5)
motion = ProjectedKinematics(sky, apertures=radii, axis_ratio=0.65, pa_deg=0)
analysis = Pipeline({
    "maps": motion,
    "rings": motion.image().kinemetry(radii, min_k1=10),
})
out = analysis(stars)
spin = out["maps"]["apertures"]["lambda_r"]
profile = out["rings"]
velocity_image = ProjectionImage("velocity").apply(out["maps"])
```

The aperture shape here is fixed. The velocity ellipses are free.
`motion.image()` selects velocity and preserves physical pixel edges.
The raw maps use (nx, ny) order. The adapter returns (ny, nx).
Use `ProjectionImage` to try other settings on an existing result
without projecting the particles again.
For just the mass-weighted velocity profile use
`sky["los_velocity"].image.kinemetry(radii)(stars)`.

To include seeing, mix the flux and velocity moments first. The kernel
below has a standard deviation of 1.2 pixels. A measured
`KinematicsResult` also exposes `image("dispersion")` and `image("v_rms")`.

```python
dy, dx = np.indices((9, 9)) - 4
psf = np.exp(-(dx**2 + dy**2) / (2 * 1.2**2))
blurred = sky.kinematics(psf=psf, apertures=radii, axis_ratio=0.65)(stars)
seeing_profile = blurred.image().kinemetry(radii, min_k1=10)
```

## Interpret the profile

Angles increase from +x towards +y. `pa_deg` is the receding side in
[0, 360). If +x is east and +y north, the astronomical PA east of north
is `(90 - fit.pa_deg) % 360`. Check the detector orientation first.
Use a well-measured reference ring to follow a twist through the zero
degree boundary. The directed difference retains reversals. For an
undirected gradient axis pass `directed=False`.

```python
if usable.any():
    reference = fit[usable].get_closest(8)
    turn = fit.pa_offset_deg(reference.pa_deg)
    print(turn[usable])
    psi = np.linspace(0, 2 * np.pi, 181)
    residual = reference.model(psi) - reference.model(psi, circular=True)
```

With a Matplotlib axes `ax`, draw the image in its native coordinates
and call `fit[usable].plot(ax, color="white")`. The numerical fit does
not need a figure. Index by row, slice, boolean selection or column name.
As for isophotes, `fit.get_closest(8, valid_only=True)` ignores failed
rows but retains valid fits near the axis ratio bounds.

| Quantity | Interpretation |
| --- | --- |
| `q` | Minor-to-major ratio of the velocity ellipse. A velocity field alone need not give a unique inclination. |
| `axis_pa_deg`, `a0`, `a1`, `b1`, `a3`, `b3`, `a5`, `b5` | Reference angle, constant and signed sine/cosine terms. A free axis is in [0, 180). Negative B1 puts the receding side 180° away. |
| `k1`, `k3`, `k5` | Amplitudes sqrt(A² + B²) in input velocity units. A low k1 destabilizes PA and ratios. |
| `k5_over_k1`, `rms` | Dimensionless fifth harmonic relative to rotation and unweighted RMS of residuals about the full model. |
| `k1_err`, `k5_err`, `k5_over_k1_err` | First-order errors at fixed geometry with independent pixels or labelled bins. Missing when no error map is supplied. |
| `coverage`, `ndata`, `nflag`, `niter` | Fraction of usable samples, accepted and rejected counts and refinement iterations. |
| `valid`, `q_at_bound` | Valid rows have stop code 0 or 4. Review any free q within 2 × 10⁻⁸ of a search limit, even if valid. The flag leaves the measured q unchanged. |

All requested radii stay in order. Stop codes 1, 2 and 3 mean too little
coverage, iteration limit and singular sampling. Code 4 means both geometric
parameters were supplied. Code 5 marks unconstrained q in solid-body rotation.
Code 6 suppresses direction and k5/k1 at or below `min_k1` in velocity units
or the numerical floor. The default physical floor is zero. Choose a floor
appropriate for the noise. A reversal over multiple well-resolved rings with
a rotation minimum can motivate a counter-rotating core model. Also inspect
the centre, masks, seeing and k5 itself. A large ratio alone cannot determine
the number of components.

## Fit and replay

The native solver samples uniform eccentric anomaly ψ at
(a cos ψ, aq sin ψ) before rotation. It minimizes the norm of A1, A3
and B3 from the constant and orders one and three. A grid search and
bounded local refinement are independent at each radius. On complete rings
the solver can refine several starting shapes to resolve competing minima
near a reversal. Multiple physical interpretations can still fit the field.
Pass `q` or
`pa_deg` to hold either parameter fixed, or both to skip the search.
Free q defaults to `q_bounds=(0.2, 1.0)`. The final coverage cut defaults
to 0.75. The final fit adds order five. Use an even `n_samples` from
12 to 65536 to override the default 32–4096 samples.

For an error map, weight each row by inverse interpolated variance.
Propagate the fitted amplitude derivatives back to detector pixels,
including pixels shared across samples and the k1–k5 covariance.
With `error_bins`, sum contributions within each bin before computing
variances, both within and between interpolation samples. The fit uses
marginal weights, so correlated samples can still give one bin more
leverage. Assess geometry changes and residual correlations between
bins, including PSF effects, with independent realizations when needed.

```python
from pynbodyext.calculate import CalculatorBase, Kinemetry

op = Kinemetry([2.5, 4, 6, 8, 10], mask=good, error=error, min_k1=10)
measured = op.apply(image)
recipe = motion.image().kinemetry([2, 4, 6])
replayed = CalculatorBase.from_key(recipe.signature_key)
```

The ImagePost freezes the input arrays. For large masks or errors, keep
signature array payloads with the recipe. Measured rings and profiles can
be restored through the portable value codec without the native solver.

## References and checks

The independent implementation follows the fixed-centre odd moment
method of [Krajnović et al. (2006), §§3–4](https://doi.org/10.1111/j.1365-2966.2005.09902.x).
See the [author's distribution](https://www.aip.de/en/members/davor-krajnovic/kinemetry/)
and a [published GitHub workflow](https://github.com/bderieg/kinemetry_ETG_disks/blob/c621391109ddacc7a8a3cfa450c74db0877aa938/main.py#L320-L398).
For synthetic projection and ring checks run
`uv run --no-sync python benchmarks/compare/kinemetry.py`. Add `--stress`
to check 2,916 rings in twisted discs with counter-rotating cores. Use
`--reference-dir PATH` for a trusted local copy of the
[MAGPI variant](https://github.com/r-bagge/MAGPI_kinematics/blob/7bcba4391649b45131c63a92a0a3e154487ddde9/kinemetry.py#L667-L763).
The benchmark aligns angular conventions. Its external reference uses
triangulated interpolation and different sampling, so differences are expected.
