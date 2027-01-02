# Bin queries, profiles and images

[简体中文](README.zh-CN.md) · [Calculators](../README.md) · [Property migration and conventions](MIGRATION.md) · [ADR-033](../../../docs/adr/0033-bin-measurements-and-posts.md) · [Image operations](../../imaging/README.md) · [Maintenance](AGENTS.md) · [Adding scientific providers](../../extensions/README.md)

Start with the [three-star example](../../../README.md#30-second-quick-start) to try the API without a snapshot file.

When constructing `Bin1D`, supply one definition per axis. Use a positive integer
count such as `Bin1D("r", nbins=25)`, explicit `edges`, or both `lows` and `highs`.
Only generated edges accept `vmin` and `vmax`. Missing limits are inferred from
finite values at execution. A count supplied by a calculator or callable is checked
then too. To inspect queries without running a measurement, replace a bare
`Bin1D("r")` with `Bin1D("r", nbins=1).queries` and use its `names()` or `describe()`.

A generated range converts a calibrated limit using its own snapshot first.
For example, a limit of `1 kpc a` at a = 0.5 selects up to 0.5 kpc on a
physical axis. Conversion to a cosmological axis requires its scale factors
on the active snapshot. A limit cannot supply a missing target epoch.
Calculated coordinates are expressed in the active frame
before generating edges and assigning particles. Explicit `edges`, `lows`
and `highs` must already match the field unit and calibration. Convert them
first if they come from a different epoch. Recompute affected products with
`Bin1D` version 2. Previously saved pins retain their original values.

Masked coordinates do not contribute to inferred limits, quantiles or cell
membership. `equaln` and `quantile` use the same final endpoint convention as
assignment. An unknown boolean particle or bin selection raises an error.
Resolve missing decisions explicitly before selecting rows.
See [ADR-096](../../../docs/adr/0096-measurement-boundaries.md).

An axis preview reports its first lower and last upper bounds. Inspect
`axis.mins` and `axis.maxs` to check gaps. A saved grid previews a few stored
columns. Use `saved.keys()` for the full list.

| Task | Entry point |
| --- | --- |
| Inspect an available quantity before running it | `axis.queries.describe("mass.mean")` |
| Read one column or compute a batch on the same particles | `bins["mass.sum"]` or `bins.query("mass.sum", "mass.mean")` |
| Pass a literal field name or an array of weights | `bins.stat("mass", "mean", weight=weights)` |
| Read particles by bin number or a Boolean mask over bins | `bins.particles_at_bin[-1]` or `bins.particles_at_bin[mask]`. Keep integers and booleans in separate selectors. |
| Keep selected columns after releasing the snapshot | `bins.select("count", "mass.sum")` |
| Try a one-off calculation on nonempty bins | `bins.queries.apply(lambda sub: sub["mass"].max())` |
| Register a reusable reduction, derived column or value operation | [Extension examples](#add-a-measurement-or-postprocessor) |

Use [Field3D.volume](../../../docs/volume_rendering.md) to project or render
one or more aligned Cartesian fields after releasing the snapshot.
On a Bin3D recipe, `cube["mass.sum.density"].volume.smooth("300 pc").slice("z", 0)`
returns an ImagePlan. Use `VolumePost` to add a measurement on the whole grid.

Use `bins[key]` to select a column. Indexing a result gives you its value immediately.
Indexing a calculator builds a recipe. The examples use a centred snapshot `sim` with its
bulk velocity removed, the disc in the xy plane and the required particle families, positions,
masses and velocities available.

## Choose several columns in one run

Use a centred, disc-aligned snapshot with stellar positions, velocities and masses.
The last column illustrates a check against a native reduction. Omit it in production.

```python
import numpy as np

from pynbodyext.calculate import Bin1D, per_bin
from pynbodyext.properties import ParamSum

rings = Bin1D("rxy", 0, "10 kpc", 40)
spin = rings.queries.spin(reference=(0, 0, 1))
total = ParamSum("mass")
job = rings.select(
    "count",
    mass="mass.sum",
    retro=spin.retrograde_fraction,
    check=per_bin(total, unit="Msol", empty=0),
)
table = job(sim.star)
assert table["retro"] is table[spin.retrograde_fraction]

occupied = table["count"] > 0
np.testing.assert_allclose(table["mass"].in_units("Msol")[occupied], table["check"][occupied])
```

`rings[total]` builds a single-column job. A calculator runs once per occupied
cell for each distinct recipe and must return a numeric scalar for selection.
Use a native statistic for large grids where possible. The default empty result
is NaN. Here `mass.sum` keeps NaN in empty cells and `check` uses zero. A fill changes only empty cells and uses the requested output unit.
An occupied cell with an undefined value keeps it. For an entirely empty sample
supply a unit explicitly if needed. A missing physical unit on a measured value
cannot be repaired by conversion. Use `grid.queries.apply` for fixed-size arrays.

Use `select` for a read-only table with no particles. Labels must be unique and
cannot hide registered scientific columns. Both aliases and the original typed
requests work on reload. For multiple branches on a live grid, pass one
`rings.with_active([spin.angle_deg, spin.retrograde_fraction])` plan to the branches.
Separate plans may assign the same particles twice.

Combine axes before applying a shared selection or transform, for example
`(x @ y).filter(stars)`. Per-bin transforms must be reversible. After a temporary
frame has been restored, read previously measured columns or rebuild the grid.
Create a fresh grid after editing particle data in place.

## Control the measurement on a live grid

Create a fresh calculator or filter when changing its parameters. A live grid
checks the recipe before reusing a cached column or particle selection.

Use `bins.queries.apply(fn, empty=-1)` for a scalar or fixed-shape result per
nonempty bin. Return a `SimArray` for physical quantities. Compatible units
convert to the first reported unit using the snapshot context. A conflicting
epoch or a conversion that overflows raises an error. Mixed physical
and bare values, or incompatible units, raise an error. Masked components become
NaN even when `empty` is different. An entirely empty grid has no reported unit.
With `vectorized=True`, return one entry per bin, including empty bins.

On spherical bins, `bins.star.axes.set_measure_type("r", "linear")` divides
stellar mass by radial width instead of shell volume. The parent and siblings
keep their own definitions. Descendants inherit the nearest override for each
axis. Pass `None` to restore inheritance. Check `bins.star["measure"]` before
interpreting the units of `bins.star["mass.density"]`.

## Measure a radial profile

```python
from pynbodyext.calculate import Bin1D

rings = Bin1D("rxy", 0, "10 kpc", 40)
r = rings(sim)
r.star["A2"].plot()
r["toomre_q_star"].plot()
bar = r.star.profile.bar(pattern_speed=True)
fit = r["v_circ"].profile.fit()

# Define a recipe once and run it on one or more snapshots.
detect = rings.profile.bar(pattern_speed=True)
peak = detect(sim.star)
if peak.detected:
    print(peak.length, peak.peak_pattern_speed)
```

`r.star` reuses the existing edges. `rings(sim.star)` determines the edges on the stars.
These can differ for equal-count bins.

A single column supports an unweighted straight-line fit to all finite points, including
points on either side of a gap. The fit uses the saved cosmological conversion factors
to remove `a` and `h` so the fitted parameters can be converted to physical units offline.
Inspect `fit.status`, `fit.mask`, `fit.slope` and `fit.intercept` for the outcome,
selected points and unit-bearing coefficients.

Bar detection uses several columns. Start from the whole one-dimensional grid.
For offline use, run `rings.with_active(["A2", "angle2", "pattern_speed2"])` on the
intended selection before saving the result. An archive can only return saved columns.

| Grid | Example columns | Definition |
| --- | --- | --- |
| 1D `rxy` | `A2`, `phase2`, `angle2`, `pattern_speed2` | The current selection contributes to the complex coefficient with exp(−imφ). Orientation is −phase/m. Speeds require velocities. |
| 1D `r` or `rxy` | `v_circ`, `omega`, `kappa`, `kappa_squared` | By default, include all selected mass at 3D radii strictly inside each sample radius, including mass inside the first edge. The older `vcirc` uses the midplane acceleration. |
| 1D `r` | `beta`, `sigma_r`, `sigma_theta`, `sigma_phi` | Subtract the mean in each spherical shell and exclude the origin. |
| 1D `rxy` | `toomre_q_star`, `toomre_q_gas`, `toomre_q_rw` | Use gravity from the current selection with stars, gas or both as tracers. Gas requires `cs`. |

Choose the gravity model before comparing speeds. The spherical default needs only
positions and masses. `method="midplane"` samples the inward radial component of
the acceleration in the disc plane. Choose a physical Plummer softening length.
The historical `vcirc` averages the magnitude of the acceleration instead and
uses the selected particles' `smooth` lengths when available. Both force models
need the compiled gravity solver. Align the disc and select all gravity sources
before choosing stellar or gas tracers.

`r["toomre_q_star"]` uses gravity from the whole selection. `r.star["toomre_q_star"]`
uses only stellar gravity. Classical stellar Q uses 3.36. Gas Q uses π and the
mass-weighted RMS sound speed. The two-component [thin-disc approximation](https://arxiv.org/pdf/1101.4519#page=4)
uses π for both terms with thermal support for the gas, so the stellar term is rescaled by 3.36/π.
For a single component, request that component's Q explicitly. Use `ToomreQ` to supply an
external rotation curve.

```python
print(rings.queries.names())  # List candidates by declared geometry.
mode = rings.queries.fourier(m=4, min_particles=20)
a4 = r.star[mode.amplitude]
curves = rings.profile.select("count", mode.amplitude)(sim.star)
mid = rings.queries.rotation_curve(method="midplane", softening="100 pc")
v = r[mid.v_circ]
print(r.queries.names(), r.queries.describe("toomre_q_rw"))
```

## Compare weighted distributions

Use `field[.transform...].statistic[@weight]`. The weight is a field name, including
any dots after `@`. For a literal field name containing dots, call
`bins.stat("v.abs", "mean")`. Save or look up that column by its returned
`.name`. The query `v.abs.mean` takes the mean of the absolute values of `v`.

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
bins = (x @ y)(sim.gas)
keys = ("vz.mean@mass", "vz.disp@mass", "vz.rms@mass", "vz.p16@mass", "vz.p84@mass")
columns = bins.query(*keys, method="inverted_cdf")
maps = bins.sph_render.query(*keys, method="inverted_cdf")
width = maps["vz.p84@mass"] - maps["vz.p16@mass"]
median = bins.stat("vz", "median", weight="mass", method="inverted_cdf")
recipe = (x @ y).with_active(["vz.icdf50@mass", "vz.p50@mass"])
```

- `mean`, `disp` (also `dispersion` or `std`), `variance`, `rms` and `skewness` use population moments.
  Variance has squared units. Skewness is dimensionless and undefined for constant data.
  Use `min` and `max` without an explicit weight.
- Particle `median`, `med` and `p0` through `p100` retain historical interpolation.
  For sorted values with positive weights the interpolation coordinates exclude
  the first weight from the prefix and total. For values [1, 3] and weights [1, 3],
  this gives a median of 2. The lower inverse CDF gives 3. Choose it with
  `icdf50`, `icdf84.5` or `method="inverted_cdf"`. A batch retains the requested
  dictionary keys and stores the chosen method in the materialized field name
  and provenance. Use the explicit `icdf` form for eager recipes and archive lookup.
- Normalized measurements skip nonfinite pairs and zero weights, reject finite negative
  weights and return NaN without support. Signed sums retain their own units.
  Supply explicit array weights as a single column in one unit. Resolve masks
  before calling, for example by setting excluded weights to zero.
- SPH multiplies the input weight by the kernel contribution at each cell centre.
  The default now uses the same support for all statistics. For historical
  renderer comparisons use `bins.sph_render(sampling="pynbody")`. This opt-in
  supports count, sum, mean and RMS with the upstream pixel assignment and
  single-precision range. Check unit scales before using it.
- [Camera queries](../../viz/README.md#query-distributions-along-a-ray) use path length.
  To reproduce a constant-cell `vz.p50@rho` camera measurement, group the same
  chord records by pixel and use `vz.icdf50@column` with `column = rho * length`.
  Batch compatible queries to share the neighbor list, sorting and moment calculations.

## Reuse SPH smoothing lengths across maps

Prepare the gas once, then change the projection or resolution while keeping
the particle selection fixed. The grid converts the lengths to its own units.

```python
from pynbodyext.calculate import Bin1D, prepare_sph

gas = sim.gas
lengths = prepare_sph(gas, cache=".cache/sph")
print(lengths.smooth, lengths.cache_hit)
x, y, z = (Bin1D(axis, "-8 kpc", "8 kpc", 256) for axis in "xyz")
face = (x @ y)(gas).sph_render(prepared=lengths, sampling="pynbody", workers=2)
maps = face.query("vx.mean@mass", "vy.mean@mass", "vz.rms@mass")
edge = (x @ z)(gas).sph_render(prepared=lengths)["mass.sum"]
```

For a single grid, `bins.sph_render(cache=".cache/sph")` prepares lengths on demand.
Choose either a directory or `prepared=lengths` on the view. With `cache=None`
or `"memory"`, keep the returned `PreparedSPH` object for reuse across grids.
Only smoothing lengths go to disk. `cache_hit` reports a verified disk read.

- The default `smooth="snapshot"` honours `sim["smooth"]`, including manually set
  values. A hit can skip the neighbour search for a whole family without stored
  lengths. Slices still check the parent field because neighbours may lie outside
  the selection. Use `smooth="kdtree"` to estimate lengths on the selection itself,
  ignoring stored values. The view inherits the prepared source.
- Validation checks the snapshot, families, selection and order, positions, masses,
  available IDs, units, conversion context, periodic box, solver settings and versions.
  Missing or damaged disk entries are rebuilt atomically. A mismatched prepared
  object raises `ValueError` when the grid builds its render plan. After editing
  the snapshot, refresh any stale `smooth` field and rebuild the preparation and views.
- Only `sampling="pynbody"` runs independent projections concurrently. In one
  `.query()`, means and RMS share a denominator only when weights and finite
  sample masks match. Each image retains particle order. Use `workers=1` for
  serial execution, `None` (default) for up to four workers or a positive integer
  for an explicit limit. Kernel instances run serially. Default `sampling="center"`
  keeps its original cell-centre sampling and ignores the worker limit.

### Reuse pynbody lengths and trees

For repeated maps of one family in a live snapshot, use the default `gas["smooth"]`.
If the file lacks the field, pynbody derives and retains it on first access.
Reading the existing field requires no new preparation or tree. A slice inherits
its parent neighbourhood. Choose `smooth="kdtree"` to redefine neighbours within
the selection. This can borrow a tree for that selection and still runs the
search. Pass the same `prepared` object across grids to reuse that result.

An explicit search preserves the original field and its provenance and restores
an existing tree smoothing reference so a later `rho` calculation can choose
compatible neighbours. Disk hits leave the snapshot untouched. First access
to `rho` can still trigger a search. Avoid concurrent writes to the same tree.
Refresh stale trees and derived fields after changing positions, box size or
neighbour count.

### Two-dimensional centre sampling

On suitable grids `sampling="center"` skips particle images that cannot touch
the current slab, preserving periodic copies and addition order. Query `"count"`,
`"mass.density"` and `"temp.sum@mass"` together to share kernel weights and
accumulate directly. Batches with means, dispersions, percentiles, extensions
or extreme weights keep the pair reduction. Native parallelism follows OpenMP
and `OMP_NUM_THREADS`. NumPy remains available without the extension.
See [native implementation](../../../cpp/README.md) and [benchmarks](../../../benchmarks/README.md).

## Measure and process an image

```python
x = Bin1D("x", "-8 kpc", "8 kpc", 128)
y = Bin1D("y", "-8 kpc", "8 kpc", 128)
mass = (x @ y)["mass.sum"]
image = mass(sim.star).image
print(image.gini(), image.m20())
clumps = image.clumps(threshold="1e5 Msol", min_pixels=5)

blurred = mass.image.psf(fwhm=0.5)
gini = blurred.gini()
print(gini(sim.star))
```

Gini and M20 here describe the stellar mass distribution. For photometry, pass flux in
the desired band and set `surface_brightness=True` for surface brightness inputs.
Rows correspond to y and columns to x. Grid-aware masks are reoriented automatically.
Supply plain arrays in image order.

A bare kernel width uses the axis units. You can also supply `"500 pc"`,
`pynbody.units.Unit("500 pc")` or a scalar `SimArray`. Binned images retain
`a` and `h` for physical width and threshold conversions after storage.
`.smooth(sigma=...)` and `.noise(sigma=..., seed=42)` return images for further
processing. Connected-component results include `labels`, `count`, `gini` and `m20`.
The full image API is available through `image.process` and `image.display`.

```python
from pynbodyext.calculate import Gini, ImageClumps, Pipeline, PSF

# Configure ImageClumps once as a reusable, replayable ImagePost.
segments = ImageClumps("1e5 Msol", min_pixels=5)
groups = segments.apply(image)
find_groups = segments(blurred)
smoothed_groups = find_groups(sim.star)

# This has the same signature as the gini recipe above.
job = Gini()(PSF(fwhm=0.5)(mass.image))
now = Gini().apply(image)
shape = Pipeline({"g": blurred.gini(), "m": blurred.m20()})
values = shape(sim.star)
receipt = shape.run(sim.star)
```

`op(source)` binds an operation to an upstream calculator. `op.apply(value)` processes an
existing value directly. Pipeline branches in the same scope can share upstream work.
Use `with_active` to request several columns for an archive, especially when the
measurement must finish before a temporary transform is reverted.

`Bin2D(x, y)` is equivalent to `x @ y` and `Bin3D(x, y, z)` to `x @ y @ z`.
Both share the executor used by `Bin1D`. Scalar fields have types `Field1D`, `Field2D`
or `Field3D` according to dimension. Indexing, `.query()` and `.stat()` preserve that
type for editor completion. Use `.profile` in one dimension and `.image` on
a selected two-dimensional column. For a runtime choice of axes, call `as_1d()`,
`as_2d()` or `as_3d()` to validate and narrow the result. Physical checks use actual
axis field names.

## Apply an operation to a two-dimensional field

A map job and its measured `Field2D` share the same `.post` operations. These receive
the original bin order `[x, y]`. Use `.image.post` for algorithms that expect pixels
in `[y, x]` order. Here we count occupied cells by binding the operation to the
plan and by applying it directly to a measured field.

```python
from dataclasses import dataclass
import numpy as np
import pynbody
from pynbodyext.calculate.bins.arrays import Field2D
from pynbodyext.calculate.nodes.post import Post

@dataclass(frozen=True)
class OccupiedCells(Post[Field2D, int], name="occupied_cells"):
    family = "field"

    def process(self, field: Field2D) -> int:
        return int(np.count_nonzero(np.asarray(field) > 0))

from pynbodyext.calculate import Bin1D

sample = pynbody.new(star=3)
sample["pos"][:, 0] = [-0.5, -0.5, 0.5]
x = Bin1D("x", edges=[-1, 0, 1])
y = Bin1D("y", edges=[-1, 1])
counts = (x @ y)["count"]
job = counts.post.occupied_cells()
assert job(sample) == counts(sample).post.occupied_cells() == 2
```

To ship this operation, put the imports it needs and the class in a public module under
[field_posts](../../extensions/field_posts/). Keep the sample and the calling code outside
that module. In a new process, `Post.for_family("field")` or `dir(counts.post)` discovers it.

## Add a measurement or postprocessor

```python
from dataclasses import dataclass
import numpy as np
from pynbodyext.calculate import derived, statistic, ImagePost, ProfilePost, ProfileData
from pynbodyext.imaging.image import ImageData

@statistic(version=1)
def spread(values):
    return np.ptp(values)

@derived(version=1, ndim=1, axis="rxy", requires=("count",))
def populated(grid, *, minimum: int = 10):
    return grid["count"] >= minimum

@dataclass(frozen=True)
class FinitePixels(ImagePost[int], name="finite_pixels", version=1):
    def process(self, image: ImageData) -> int:
        return int(np.isfinite(image.data).sum())

@dataclass(frozen=True)
class StrongRings(ProfilePost[int], name="strong_rings", version=1,
                  axis="rxy", requires=("A2", "count")):
    threshold: float = 0.2

    def process(self, profile: ProfileData) -> int:
        a2 = profile.columns["A2"]
        return int(np.count_nonzero((a2 > self.threshold) & (profile.columns["count"] >= 20)))

spread_mass = r["mass.spread"]
mask = r[populated(minimum=20)]
n = FinitePixels()(mass.image)(sim.star)
n_now = image.post.finite_pixels()
count_job = rings.profile.apply(StrongRings(threshold=0.3))
count_now = r.star.profile.post.strong_rings(threshold=0.3)
```

- Use `@statistic` to reduce one bin. Use `@derived` for fields aligned with the grid.
  Retrieve the default result with `r["populated"]` or pass a parameterized query.
- Declare shared inputs with `requires`. For example, two fields that need
  `"mass.sum"` can share that column on the same grid. Reuse the request
  `request = populated(minimum=20)` with `r[request]` or `r.star[request]`. Each selection
  computes its own counts. Replacing an upstream plug-in invalidates dependent
  columns, including those on retained SPH views.
- Give a weighted statistic a second argument for weights. A one-argument
  statistic such as `spread` rejects `"mass.spread@mass"`. For an SPH statistic
  supply a separate `sph=` reduction that includes the kernel weights.
- Give a derived field a distinct identifier such as `mean_stellar_mass`.
  Both `Bin1D.derived` and `BinNDResult.derived` reject dotted names. The query
  grammar reserves names such as `mass.mean`, `density` and `mass.density` even
  with `overwrite=True`. Use `bins.stat("v.abs", "mean")` for a literal particle
  field whose name contains a dot.
- A custom `BinStatisticBase.valid(cls, key)` can be called during class creation
  to check for reserved names. Refer to the class through `cls` inside this method.
- For operations on measured values only, subclass `Post[InputType, OutputType]`.
  A `ProfilePost` reads `profile.y` for one curve and declares `requires` for multiple columns.
  Use `ImagePost` for image analysis and `ImageTransform` to produce a new chainable image.
- For built-in extensions, place each definition under its [host directory](../../extensions/README.md).
  `ImagePost.available()`, `ProfilePost.available()` and `dir(image.post)` discover the corresponding
  operations on first use. Import external modules in both execution and replay processes.
  Use explicit classes for static type checking. Bump the version when the algorithm changes.

## Choose a bar pattern speed estimator

```python
from pynbodyext.properties import DehnenBar

window = DehnenBar(diagnostics=True)(sim.star)
if window.detected:
    print(window.pattern_speed, window.pattern_speed_error)
    print(window.angle, window.angle_error, window.angle_speed_correlation)
```

`.profile.bar(pattern_speed=True)` reports the speed in the peak annulus.
`DehnenBar` detects a bar in overlapping windows, then reweights individual particles
and computes flux terms independently. The default `analysis="fft"` can be changed to
`"direct"`. Supply `region=(inner, outer)` in kpc to bypass automatic detection.
`selection="fixed"` records the use of that window. The [uncertainties](https://arxiv.org/pdf/2211.00674#page=7)
assume a fixed window and exclude systematics from centring, disc orientation and window selection.
