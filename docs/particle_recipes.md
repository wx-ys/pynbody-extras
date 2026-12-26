# From particle measurements to two-dimensional maps

[简体中文](particle_recipes.zh-CN.md) · [Quick start](../README.md#quick-start) · [Analysis guides](README.md)

Run the blocks in order in one Python session. Adaptive binning needs the [`image` extra](../README.md#installation).
The synthetic snapshot uses equal masses and fixed smoothing lengths for stars, gas and dark matter
to illustrate the API. For a real snapshot, resolve periodic seams, centre the galaxy, subtract its
bulk velocity and check the units. The maps project along z. Rotate the disc into the xy plane first
for a face-on view.

```python
import numpy as np
import pynbody
from pynbody.array import SimArray

rng = np.random.default_rng(7)
sim = pynbody.new(star=4096, gas=4096, dm=4096)
sim["pos"] = SimArray(rng.normal(0, 8, (len(sim), 3)), "kpc")
sim["vel"] = SimArray(rng.normal(0, 80, (len(sim), 3)), "km s^-1")
sim["mass"] = SimArray(np.ones(len(sim)), "Msol")
sim["smooth"] = SimArray(np.full(len(sim), 1.2), "kpc")
```

## Shell flux and particle IDs

For a snapshot already centred on the galaxy and in its rest frame, measure
gas flowing out through a shell and look up particles by ID.

```python
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import RadialMassFlux
from pynbodyext.util.arrays import match_ids

outflow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow").filter(FamilyFilter("gas"))
rate = outflow(sim)  # Msol/yr
i, j = match_ids([42, 7, 18], [18, 99, 42, 18])
assert i.tolist() == [2, 0, 2] and j.tolist() == [0, 2, 3]
```

The shell includes its inner edge and excludes its outer edge. Inflow is
negative and outflow positive. The default `direction="net"` sums both.
`match_ids` requires unique reference IDs and returns paired indices in query
order, keeping repeats and omitting misses.

The [analysis guides](README.md#find-a-worked-example) cover gas transport,
stellar feedback, disc dynamics, observational diagnostics, galaxy populations
and large simulations. Use the [measurement index](../pynbodyext/properties/README.md)
to find the calculator and source file for each quantity.

## Galaxy structure and evolution

Measure the inertia tensor and principal axes of all stars about the origin.
To limit the aperture, combine the family filter with a spatial filter before measuring.

```python
from pynbodyext.calculate import Pipeline
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import InertiaTensor, PrincipalAxes

tensor = InertiaTensor().filter(FamilyFilter("star"))
shape = Pipeline({"I": tensor, "frame": PrincipalAxes(source=tensor)})
result = shape(sim)
moments, axes = result["frame"]
```

Each particle contributes `m (|r|² Id − r rᵀ)` about the current origin.
`result["I"]` and the ascending principal moments have units of M☉ kpc².
Column `axes[:, i]` belongs to `moments[i]`. The axes form a right-handed
orthonormal frame. Signs are arbitrary and axes in a degenerate subspace
are non-unique. Apply any temporary centring transform to the whole pipeline.

For a segmented galaxy image, supply linear flux per pixel. Set
`surface_brightness=True` on either method to integrate over bin areas.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData

image = ImageData(np.array([[1, 0], [0, 3]]))
segment = np.ones(image.shape, dtype=bool)
stats = image.process.morphology
print(stats.gini(mask=segment), stats.m20(mask=segment))  # 0.83333, -0.60206
```

True pixels with finite values enter the measurement. Gini uses absolute
fluxes and requires two pixels. M20 requires nonnegative fluxes and uses
pixel centres in compatible spatial units. It sums the brightest whole
pixels to at least 20% of the flux, including ties. Zero total flux or a
zero total second moment makes the respective measurement undefined.

Run [the four-particle example](../examples/compare_galaxies.py) to compare two
[histories by redshift](database.md#compare-two-histories-by-redshift),
set a particle budget on batches and plot a SubLink merger tree.

## Radial profiles and two-dimensional bins

Use `Bin1D` for a profile or combine axes with `@` for a map.
A particle statistic has the form `field[.transform...].statistic[@weight]`.
For example, `vz.abs.mean@mass` gives the mass-weighted mean of |vz| in each bin.
Registered quantities such as `count` have their own names.

```python
from pynbodyext.calculate import Bin1D
from pynbodyext.filters import FamilyFilter, Sphere

# Divide the particles within 30 kpc into 20 equal-count radial bins.
r = Bin1D("r", vmin="0 kpc", vmax="30 kpc", nbins=20, mode="equaln")
profile = r(sim)

profile["count"]              # particles per bin
profile["vz.mean"]            # the `mean` of the `vz` array
profile["vz.abs.mean@mass"]   # transform |vz|, then the mass-weighted mean
profile["vz.sum@mass"]        # line-of-sight momentum
profile["vz.disp@mass"]       # mass-weighted population dispersion
profile["enclosed_mass"]      # cumulative mass through each shell
profile["mass.sum"].plot()
(profile["mass.sum"] / profile["count"]).plot()  # arithmetic preserves the binned result type

profile.star                  # the same bins, star particles only
profile[Sphere("30 kpc") & FamilyFilter("star")]  # the same bins, one subset

# two axes make a map: the same queries, one answer per cell
bins2d = (Bin1D("x", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="x")
          @ Bin1D("y", vmin="-30 kpc", vmax="30 kpc", nbins=128, alias="y"))(sim)
```

For fixed boundaries, pass `edges=` or paired `lows=` and `highs=`.
Use `profile.stat.keys()` to see example statistic names or
`profile.queries.describe("vz.disp@mass")` to inspect a query.
A weighted sum has the product units of the field and weight.
A mean or dispersion retains the transformed field units. Variance has
squared units and skewness is dimensionless. See the
[percentile conventions](../pynbodyext/calculate/bins/README.md#compare-weighted-distributions)
before comparing particle and camera measurements. An empty shell
contributes zero to a 1-D `enclosed_mass` profile. Its own `mass.sum` stays
NaN, and an invalid mass in an occupied shell still propagates.

Transforms run on individual particle values. `abs` preserves units, and
`square` and `sqrt` use pynbody's unit arithmetic. `log` and `log10` give
dimensionless values relative to one current input unit. Convert fields to
the same units before comparing logarithms across snapshots.

## SPH maps

To smooth a sparse map with the particle kernels, use the same queries on
`sph_render`.

```python
bins2d.sph_render["mass.sum"]         # per-cell mass, kernel-smoothed, same units
bins2d.s.sph_render["count"]          # kernel-weighted star count, possibly fractional
bins2d.sph_render["vz.abs.mean@mass"] # transform |vz|, then the mass-weighted mean
bins2d.sph_render["vz.median"]        # a quantile: every particle the kernel reaches
bins2d.sph_render["mass.sum.density"] # a derived density, smoothed before the ratio
bins2d.sph_render["gas_fraction"]     # a derived property declared allow_sph=True
```

Use two or three distinct spatial axes with evenly spaced bins. The default
sampler evaluates each kernel at cell centres. Batch several maps with
`bins2d.sph_render.query("vz.mean@mass", "vz.disp@mass")` to reuse neighbours.
For historical comparisons, `bins2d.sph_render(sampling="pynbody")` uses
pynbody's pixel assignment for count, sum, mean and RMS.

Every particle needs a smoothing length. For mixed families without a common
field, use `bins2d.sph_render(smooth="kdtree")`. Configure `kernel`,
`smooth_floor` and `wrap` on the same view. The result caches each configured
view and its measurements.

## Image post-processing and visualization

Each query on a two-dimensional grid can produce an image. `bins2d["mass.sum"].image`
returns an `ImageData` with the measured values, bin edges, units and labels.
Use `image.display.*` to draw it and `image.process.*` to process it.

```python
from pynbodyext.plot import image

bins2d.imshow("mass.sum", log=True, colorbar=True)           # draw the mass map

mass = bins2d["mass.sum"].image
smoothed = mass.process.smooth.gaussian(fwhm=1.0)            # NaN-aware, fwhm in axis units
observed = smoothed.process.psf.convolve(fwhm=3.0)           # simulate PSF blurring
detected = observed.process.noise.poisson(exposure=0.05, rng=1)       # seeded, maskable
restored = observed.process.psf.wiener(image.gaussian_psf(fwhm=3.0))  # Wiener estimate

velocity = bins2d["vz.mean"].image                           # a velocity map
binned = velocity.process.adaptive.bin(bins2d["mass.sum"], target_nbins=200)
binned.display.imshow(cmap="sauron", symmetric=True, colorbar="bottom")
velocity.display.contour(levels=[-100, 0, 100], colors="w")  # on the same axes

gas, dm = bins2d.gas["mass.sum"].image, bins2d.dm["mass.sum"].image   # two maps, one figure
gas.process.compose.imshow(
    dm, style=image.MapStyle(cmap="inferno", stretch="log"), other_style=image.MapStyle(cmap="cividis")
)
```

Processing operations such as Gaussian smoothing return a new `ImageData` and record
the conversion in `.ops`. Display calls draw the image. For arrays, use functions such as
`gaussian_smooth` or `compose_maps`. Obtain the two masks with
`mask1, mask2 = gas.process.compose.masks()`.

[Choose colours and check their sources](plot_colors.md) with
`image.cmaps.ColorScheme`. Try `arepo_cubehelix` for density, Cappellari and
Emsellem's `sauron` with symmetric limits for velocity, and `twilight_shifted`
for a full period. Install the `image` extra for adaptive binning and `cmyt.*` maps.
