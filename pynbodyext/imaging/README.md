# From numerical fields to images

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Figures](../plot/README.md) · [Maintenance](AGENTS.md)

Use `pynbodyext.imaging` for a measured array or a detached volume. To select
particles, bind a calculator or measure several fields along the same rays,
start with [viz](../viz/README.md). A scalar image is an
[ImageData](image/data.py). Read `image.data[y, x]` for values and keep the
image object for bin edges, axis and value units, labels and processing history.

| Starting point | Obtain an image |
| --- | --- |
| A two-dimensional [bin result](../calculate/bins/README.md) | `bins["mass.sum"].image` transposes the typed grid once. A non-spatial axis may describe a quantity such as temperature. |
| A live spatial bin result with uniform axes | `bins.sph_render(wrap=False)["mass.density"].image` uses the selected particles and smoothing kernels. Set wrapping for your domain. A 2-D SPH projection has no camera depth cut. |
| An array in row and column order | `from pynbodyext.imaging.image import ImageData`, then `ImageData(array, extent=(xmin, xmax, ymin, ymax))`. Use `x_edges` and `y_edges` for uneven bins. |
| A Cartesian or Voronoi volume | Specify a [Camera](../util/camera.py) and a field statistic. For several outputs use `viz.scene(volume).observe(request)`. Keep the observation for camera registration. |

## A column density with known path lengths

This orthographic camera spans 4 × 2 kpc and samples 8 × 4 pixels. Each ray
crosses two cells for 1 kpc each. The column density is 5 solar masses per
square kpc at every pixel. The PSF produces a separate image.

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext.imaging.volume import Camera, VoronoiVolume

gas = VoronoiVolume(
    [[0, 0, -0.5], [0, 0, 0.5]],
    rho=SimArray([2.0, 3.0], "Msol kpc^-3"),
)
camera = Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (8, 4))
column = gas.project(camera, field="rho", statistic="integral")
assert column.data.shape == (4, 8)
np.testing.assert_allclose(column.data, 5.0)
np.testing.assert_allclose(column.pixel_size, (0.5, 0.5))
blurred = column.psf(fwhm="1 kpc")
```

The camera takes `(nx, ny)`. Array shape and pixel size follow `(ny, nx)` and
`(dy, dx)`. The detector spacing is independent of the output figure's DPI.
On uneven grids, use the individual edges. With no edges the pixel centres are
`i + 0.5` and the drawing spans `[0, nx] × [0, ny]`.

## Photometric decomposition

Fit a linear image with `image.post.decompose(model="bulge+disk", psf=kernel, variance=var)`.
For mass use `image.post.decompose(model="disk", kind="mass")`. Inspect `result.model`,
`result.residual`, `result.band.aperture_ratios` and `result.flags` before using
fractions. See the [guide](../../docs/photometric_decomposition.md).

## Elliptical isophotes

Run `fit = image.fit_isophotes([10, 15, 20], sma0=15)` on linear
intensities with the C++ extension. The result is an `IsophoteList`.
Read `fit.sma`, `fit.ellipticity`, `fit.pa` and `fit.intensity` as
arrays. Distances use the x-axis unit and angles use radians.
Each `fit[i]` is an `Isophote` with the same attributes for one ring.
If `fit.valid.any()`, use `ring = fit[fit.valid].get_closest(15)`
and `ring.plot(ax, color="orange")` to overlay the nearest valid ring
on the image axes.

Near a circle, compare `eps * cos(2 * pa)` and `eps * sin(2 * pa)`
across rings because the position angle alone is poorly constrained.
Version 4 of the Post supports `method="auto"`, `"classic"` or
`"simultaneous"` and `sampling="polar"` or `"eccentric"`. Shared pixels
enter both `int_err` and the geometry-aware mean error `int_err_fit`.
The [fitting guide](../../docs/isophotes.md) covers noise assumptions,
aperture sums, masks, fixed geometry and recipe replay.
Use `image.isophote(threshold)` for the area and moments of one brightness
selection.

## Velocity rings

On a mean LOS velocity map use `fit = image.kinemetry([2, 4, 6])`.
Check `fit.valid` and `fit.q_at_bound` before interpreting the receding
angle `fit.pa_deg`, axis ratio `fit.q`, rotation amplitude `fit.k1` and
`fit.k5_over_k1`. See [Kinemetry](../../docs/kinemetry.md) for an IFU
example, detector errors, projection recipes and angular conventions.

## Missing pixels and physical scales

Attach one unit to the whole array. `ImageData`, `as_image` and `viz.image` keep
that unit and any snapshot conversion factors. A requested unit converts the
values, including on explicit axes. For a detached array, supply missing
cosmological factors when you create the image.

```python
from pynbody.array import SimArray
from pynbodyext.imaging.image import ImageData

mass = SimArray([[1.0, 2.0], [3.0, 4.0]], "Msol h^-1")
image = ImageData(mass, units="Msol", conversion_context={"h": 0.5})
assert image.isophote("4 Msol")["area"] == 3
```

`ImageData` and `as_image` may share unmasked input storage. Use `viz.image` to
copy a raw array or declare its axis order. Leave typed bin fields in their
original order. Their adapter handles the transpose.

`ImageData.from_bins(grid, "mass.sum", units="kg", x_units="pc")` converts
both the masses and the x edges when they carry units. An incompatible target
raises an error. Bare numbers can still acquire a label without rescaling.
For `with_data` and `ImageOps.derive`, pass one unit or mask on the entire
replacement array. Individual pixels with units or masks are rejected.

A NumPy masked array marks missing samples with `True`. `ImageData`, `as_image`
and `viz.image` represent these pixels as NaN. When importing an array,
`viz.image(data, mask=bad)` also excludes pixels where `bad` is true.
For processing and morphology, `image.gini(mask=galaxy)` and
`image.smooth(sigma=1, mask=galaxy)` **select** the true pixels. Use
`galaxy = ~bad` to select all observed pixels.

For mixed physical and comoving axes, supply the image epoch, for example
`conversion_context={"a": 0.4, "h": 0.8}`. M20 uses it to express both
coordinates in the same unit. A PSF given in physical units requires
uniform spacing along each axis, in any choice of length unit.

## Next steps

- [Image operations](../plot/image/README.md) cover smoothing, noise, adaptive bins, morphology and custom operations. `image.display.normalize()` also works without loading Matplotlib.
- [Volume rendering](../../docs/volume_rendering.md), [time sequences](../../docs/evolving_volumes.md) and [stellar emission](../../docs/conservative_starlight.md) cover ordered transfer and linear colour bands. A named transfer colour requests Matplotlib colour lookup. Stored RGB triples replay numerically.
- [Draw a figure](../plot/README.md) with `column.display.draw()` or `plot.panels.draw`. Plotting and numerical imports expose the same `ImageData` class. For internal imports, the numerical modules now live in `imaging.image` and `imaging.volume`.
