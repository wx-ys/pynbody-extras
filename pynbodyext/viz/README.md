# Visualize simulations and arrays

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Volume physics](../../docs/volume_rendering.md)

Use `from pynbodyext import viz`. A scene wraps a selected source. With a measurement it computes immediately. With a Calculator it builds another Calculator that supports signatures, cache reuse and replay. The source stays available as `scene.source`.

[Compare stellar components](../../docs/stellar_maps.md) with `viz.stellar_overview(parts)`. Use `viz.stellar_maps` for one observation, `viz.stellar_panels` for shared scales, `viz.stellar_rgb` for overlays and `viz.stellar_joint` for orbital coordinates. These calls accept measurements from the existing stellar decomposition.

Compare [orbit mixtures](../../docs/schwarzschild.md), targets and residuals with `viz.orbit_panels`. Inspect candidate families, mass distributions and fit sensitivity with `viz.orbit_family_panels`, `viz.orbit_distribution` and `viz.orbit_sensitivity`.

For particles, [colour and combine populations](../../docs/particle_rendering.md) with `viz.particles` or [measure finite SPH sightlines](../../docs/sph_cameras.md) with `viz.scene(gas).sph()`. See [large previews](../../docs/particle_scaling.md) and [particle motion and camera rigs](../../docs/particle_motion.md).

[Explore and replay a camera](../../docs/interactive_observations.md) to compare a density map and a velocity map in linked windows. See [SPH sampling](../../docs/particle_previews.md), [threshold surfaces](../../docs/threshold_surfaces.md) and [optional GPU effects](../../docs/preview_effects.md).

Use [one colour scheme](../../docs/plot_colors.md) across images, panels, tile previews and recorded views.

For [numerical work](../imaging/README.md), stop at `obs.image(name).data`.
The camera takes `(nx, ny)`. Index the resulting array as `[y, x]`.
To [compose panels](../../docs/observation_panels.md), pass measured images to
`pynbodyext.plot.panels.draw` or pass an observation to `viz.panels` to keep
its camera. `panel.inset` can reuse existing pixels. To request finer samples,
measure `scene.observe(request.subview(roi, resolution=(nx, ny)))` first.

## Observe a Cartesian array

```python
import numpy as np
from pynbodyext import viz

z, y, x = np.indices((4, 6, 8))
volume = viz.grid(
    {"rho": 1.0 + z, "temp": 100.0 + 10.0 * x},
    axes=("z", "y", "x"),
    edges=(np.arange(5), np.arange(7), np.arange(9)),
    units={"rho": "Msol kpc^-3", "temp": "K"},
)
cam = viz.Camera((4, 3, 2), (0, 0, 1), (8, 6), 4, (8, 6))
tf = viz.TransferFunction().constant(color="steelblue", weight_field="rho",
                                     reference="2 Msol kpc^-3")
request = (viz.view(cam)
           .integral("rho", name="column")
           .mean("temp", weight="rho", name="temperature")
           .coverage("rho")
           .render(tf))
obs = viz.scene(volume).observe(request)
np.testing.assert_allclose(obs.image("column").data, 10.0)
rgb = obs.bands.to_rgb()
linear_frame = obs.to_frame()
```

Bare lengths are kpc. Give edges in the same order as the input dimensions. Supply one more edge than samples on each axis. A single unnamed field becomes `values`. Units label bare arrays or convert unit-bearing ones. The adapter copies inputs and maps masked samples to NaN. For a 2D image use `viz.image(array)` with rows y and columns x, or pass `axes=("x", "y")` for bin order.

The camera looks through four cells of unit depth with densities 1, 2, 3 and 4. Each pixel has column density 10 Msol/kpc². The weighted mean uses density times path length. `obs.image("rho_coverage")` measures the valid path fraction for that field. `obs.coverage` and `obs.transmittance` describe the optional render. Scientific projections are independent of RGB opacity. `obs.band("R")` is linear. Stretch only for display. `viz.View.from_dict(request.to_dict())` restores the settings, including the camera and transfer function.

Use `viz.panels(obs, fields=["column", "R"])` to display the measured column
beside a linear band. The same selection works with `viz.partition` and a
tile window containing both outputs. Without `fields`, the figure shows
the scientific maps if available, otherwise the bands. For a shared name,
the map takes priority. Use `obs.band("R")` to select that band explicitly.

## Query distributions along a ray

The direct `project` entry points accept the same reduction names and aliases.
They reject a weight on `integral`, `coverage`, extrema and peak depth. Negative
input weights raise an error on all three geometries. A reconstructed field may
still cross zero within a cell. For camera percentiles `icdf50` and `p50` are
equivalent. For [particle queries](../calculate/bins/README.md#compare-weighted-distributions)
select `icdf50` explicitly for this definition.

Use `View.query(*keys)` on a Cartesian grid, a Voronoi mesh or a measured leaf grid. Each key becomes the output name. The following example continues with the four equal-length cells above.

```python
keys = ("rho.mean", "rho.disp", "rho.p16", "rho.p50", "rho.p84", "rho.rms", "rho.skewness")
maps = viz.scene(volume).observe(viz.view(cam).query(*keys))
width = maps.image("rho.p84").data - maps.image("rho.p16").data
np.testing.assert_allclose(maps.image("rho.p50").data, 2.0)
np.testing.assert_allclose(width, 3.0)

request = viz.view(cam).query("temp.disp@rho", "temp.p84.5@rho", "rho.peak_depth")
sigma = viz.scene(volume).observe(request).image("temp.disp@rho")
```

| Query suffix | Operation |
| --- | --- |
| mean, disp or dispersion or std, variance, rms, skewness | Population moments. Skewness is dimensionless and undefined at zero variance. |
| p0 through p100, med or median | Inverse cumulative path distribution. Decimal percentages are allowed. |
| weight_integral | Effective path weight for the finite field. |
| integral, coverage, min or minimum, max or maximum, peak_depth | Unweighted path operations. |

Only the first three rows accept `@weight`. Ordinary weights are physical lengths. With `@rho` each constant piece contributes density times length. Use finite nonnegative weights. Zero weight contributes no mass and a distribution with no support yields NaN. Reconstructed weights contribute only on their positive intervals. Supply a transformed scalar explicitly. Particle sums, transform pipelines and custom bin statistics have no implicit camera mapping. Existing field lookups stay literal. Call `view.percentile("temp", 84.5, weight="rho", name="hot")` to choose a different name.

At percentage q, take the lowest value at which cumulative weight reaches q percent. Endpoints give the limits of positive support. Constant plateaus retain their full probability, so splitting a uniform cell preserves the result. With equal depths and values 1 through 4 the camera median is 2. BinND and SPH retain their sample interpolation convention. The same key can therefore represent different sampling measures.

Linear reconstruction splits each chord at limiter and weight crossings. The cumulative measure between consecutive field values is quadratic. The optional C++ extension shares sorted endpoints for percentiles of the same field and weight. Three-point Gaussian quadrature integrates the weighted third moment. Rebuild the extension to accelerate percentile queries. Older wheels use the Python fallback.

Use one unit-bearing array per input column for X-ray maps, leaf deposition and transfer profiles. Convert individual quantities before stacking. Region lengths must be unmasked. When comparing layers, supply each image's own cosmological conversion context. For sparse tile previews with linear or log scaling, automatic limits settle on the first usable range. Choose explicit bounds to fix the same scale across files.

## Measure dispersion and locate peaks

Use the [AREPO reader](../../docs/arepo.md) for a split snapshot. The [gas kinematics example](../../examples/viz_arepo.py) checks that excluded generators cannot affect the camera. For the Cartesian volume above, the densest cell spans depths 3 to 4 kpc. Its midpoint is 3.5 kpc from the near plane.

```python
from pynbody.array import SimArray

request = (viz.view(cam)
           .mean("temp", weight="rho")
           .std("temp", weight="rho")
           .weight_integral("temp", weight="rho")
           .peak_depth("rho"))
maps = viz.scene(volume).observe(request)
np.testing.assert_allclose(maps.image("temp_weight_integral").data, 10.0)
np.testing.assert_allclose(maps.image("rho_peak_depth").data, 3.5)
panels = viz.panels(maps, fields=["temp_mean", "rho_peak_depth"])
panels["temp_mean"].scalebar("2 kpc")

curve = viz.transfer_profile(
    tf, "rho", SimArray(np.linspace(0, 5, 101), "Msol kpc^-3"),
    length="500 pc", samples=1.0 + z, bins=10,
)
axes = curve.draw()
```

- `minimum`, `maximum` and `peak_depth` use finite samples. With `mesh.with_gradients("v", "rho", limit=True)`, extrema include the limiting values on each side of a cell interface. The first maximal chord wins a tie. Depth runs from the near plane to an isolated peak or the midpoint of its plateau, including any distance before entering a finite volume.
- `variance` and `std` use path weights, optionally multiplied by a nonnegative field. `weight_integral` returns the denominator in kpc times weight units. A ray with no support has zero denominator and undefined moments. A reconstructed dispersion includes variation within a chord. Two-point Gauss integration handles each linear piece between limiter transitions and weight zeroes. Retain enough neighboring sites for the gradient fit when cropping a mesh.
- `viz.scene(tree)` accepts a measured `LeafGrid`. Camera batches share ordered crossings for projection and rendering. The optional C++ extension accelerates finite and periodic traversal. Rebuild it after upgrading. The Python traversal remains available as a fallback and for `viz.ray_profile`. Recreate the scene after changing the measurement. Leaf recipes and tiled writing are outside this adapter.
- For observer-frame energy and photon intensities see the [X-ray camera guide](../../docs/xray_maps.md).
- [Compare panels and link a ray](../../docs/observation_panels.md) to inspect velocities, particles and halo locations. A transfer scan uses increasing physical coordinates. For a multivariate transfer, supply each other input in `fixed` as a scalar with the appropriate units. Bare samples use the scan units. `log=True` requires positive scan coordinates. The RGB emission and grey opacity are per kpc. `rgb`, `transmittance` and `stellar_transmittance` describe one homogeneous slab. The optional histogram sums counts or sample weights within the scan range.

## Choose a source

| Starting point | Entry point | Result |
| --- | --- | --- |
| Live particle selection | `viz.scene(gas).grid(width="40 kpc", resolution=128, method="cic")` | Scene with a finite Cartesian grid |
| Live gas generators | `viz.scene(gas).voronoi(fields=("rho", "temp"))` | Scene with a reusable index built on first observation |
| Voronoi recipe | `viz.scene(viz.VoronoiMeasurement(("rho", "temp"))).observe(request)` | RenderPlan |
| Bin2D or Bin3D | `viz.scene(bins, key="mass.sum.density")` | Scene with a plan or measured field |
| Stored result | `viz.scene(db.fetch(ref))` | Same adapter as for its value |

Select the particle family and coordinate frame first. The grid center defaults to the origin. NGP, CIC and SPH deposition use the existing Bin3D queries (`"ngp"`, `"cic"`, `"sph"`). An unweighted deposit gives the deposited sum per cell volume. With `weight_field` it gives a weighted mean. Set `smooth_field` for SPH. Periodic deposition still produces a finite camera volume. Set `boxsize` explicitly for periodic Voronoi geometry. Recreate a scene after changing its generator data.

## Compose measurements and posts

```python
from pynbodyext.calculate import Bin1D, Bin2D, Bin3D

axes = [Bin1D(k, "0 kpc", f"{n} kpc", n) for k, n in zip("xyz", (8, 6, 4))]
plane = viz.image(Bin2D(*axes[:2]), key="mass.sum.density")
cube = Bin3D(*axes)
density = viz.grid(cube[cube.queries.deposit("mass", method="cic").density])
plan = viz.scene(density.smooth("0.4 kpc")).observe(viz.view(cam).integral(name="column"))
statistic = plan.image("column").psf(fwhm="0.5 kpc").gini()
```

Here `plane` is an ImagePlan and `density` is a VolumePlan. Use `statistic(gas)` to evaluate the chain. `plan.run(gas)` returns a Result. A request with rendering yields a RenderPlan, which also returns an Observation. Both `plan.image(name)` and `plan.band(name)` feed ImagePost. For direct rendering on a measured volume, `scene.render(cam, tf)` returns a RenderResult. Existing CameraPath, EvolutionFrame and VolumeSequence remain available for time-dependent work.

Use `viz.image(source, key="R")` to select a linear band from a rendered frame, observation or render plan. For a custom band, use its configured name. Selection on a plan returns an ImagePlan and leaves the data untouched until evaluation. If a scientific map and a band share a name, `key=` selects the map. Call `obs.band("R")` or `plan.band("R")` to select the band explicitly. Set `batch_size` on a measured scene when rendering or observing. Recipes choose it automatically.

For a cell plane, use `viz.scene(density).slice("z", 1)`. For a gas volume with stellar emission, wrap a measured VolumeData or VoronoiVolume and a StellarLayer in `viz.scene(viz.JointScene(gas_volume, stars))`. The stars contribute to the render while scalar maps describe only the gas. CameraPath and VolumeSequence accept the same `Renderable` protocol for measured sources. EvolutionFrame records time and blend information. A cross-dissolve is for display only.

See the [AGORA example](../../examples/viz_observation.py) for a complete workflow using real Voronoi generators, a velocity transfer function, two ImagePost recipes and read-only replay.

## Share rays and move through time

`viz.scene(volume).observe(request, batch_size=1024)` traces at most 1,024 rays at a time. The default is 4,096. Multiple maps and RGB share the ordered cell segments in each batch. A compiled reducer accumulates ordinary scalar integrals, means and coverage together. The NumPy path uses the same geometry. Reconstructed Voronoi fields use their exact piecewise moments for scientific maps and midpoint samples for the transfer function. Gas opacity and stellar emission affect only the render. Bound calculators use automatic batching and keep the original View signature.

The [moving camera example](../../examples/viz_timeline.py) runs without simulation files. To use the earlier camera and request on a series, provide three zero-argument loaders returning measured scenes with matching `rho` and `temp` fields in a shared physical coordinate frame. A loader can return `viz.scene(viz.load(db, ref))` for an open database and a pinned reference. Capture each reference separately in the loader.

```python
from pynbody.array import SimArray
from pynbodyext import viz

request = viz.view(cam).integral("rho", name="column").render(tf)
series = viz.VolumeSequence.from_times(
    SimArray([0, 40, 100], "Myr"), [load_early, load_middle, load_late]
)
path = viz.CameraPath.orbit(cam, 5, axis=(1, 0, 0), sweep=82, endpoint=True)
movie = series.timeline(path, times=SimArray([0, 20, 40, 70, 100], "Myr"))

for sample, obs in viz.observe_timeline(movie, request, batch_size=1024):
    print(sample.time, sample.source_indices, obs.image("column").units)

for frame in movie.render(tf):
    rgb = frame.to_rgb(white=3, softening=0.03)
    print(frame.time, frame.is_snapshot, frame.fraction)
```

There are three measured outputs at 0, 40 and 100 Myr and five display frames. The first loop applies the View settings at each exact snapshot pose. Only the camera changes in the template. The second loop renders both adjacent volumes at the same pose and transfer before blending the linear images. The two loops are independent. If only the exact views are needed, display `obs.to_frame()` from the first loop.

- Supply one pose per output. Omit `times` for one pose per snapshot or use `dissolve_frames=len(path)` for equally spaced times. Explicit times must be strictly increasing within the available interval. Bare times are Gyr. No camera interpolation is implicit.
- Iterating over `movie` yields CameraSample values without opening volumes. `movie.snapshots()` loads only exact samples. A uniform schedule can miss interior snapshots. Include every time you want to measure explicitly. A mixed display frame has no intermediate physical measurement.
- With loaders, the moving view keeps at most the two contributing scenes. Fixed camera and transfer can reuse linear images. Use `movie.render(lambda sample: tf)` for per-sample transfer settings. The callback runs once for both sides. [View.vector](../../docs/vector_views.md) projects components at each pose. Recompute preprojected scalar and transfer inputs when changing orientation.
- `series.render(path, tf, times=...)` directly streams the same display frames. `series.render(cam, tf)` keeps the camera fixed. `path.render(scene, tf)` keeps the volume fixed. CameraPath and EvolutionFrame keep their existing storage formats. Keep the pinned input list separately for replay.

## Camera keys and galaxy tracking

```python
from pynbody.array import SimArray
from pynbodyext import viz

wide = viz.Camera((0, 0, 0), (0, 0, 1), 30, 20, 512)
close = viz.Camera((4, 1, 0), (0, -1, 1), 8, 12, 512)
ticks = SimArray([0, 25, 50, 75, 100], "Myr")
path = viz.CameraPath.keyframes(
    [wide, close], key_times=SimArray([0, 100], "Myr"), times=ticks, easing="smooth"
)
```

Use `series.timeline(path, times=ticks)` for a series covering the interval. Alternatively supply increasing `(time, camera)` pairs and `frames=120` for uniform sampling. Keep the projection and resolution fixed. Positions, lens angles or widths and depth follow the same eased fraction. Orientations take the shortest rotation including roll. Exact keys retain the original cameras. Easing options are `linear`, `smooth` and `quadratic_inout`. Pass a unit-bearing vector directly to `key_times` to preserve its units. Supply `targets` when every key already points at its target. Use `CameraPath.look_at(template, observers, targets)` to build those poses without a roll jump at the pole.

The [tracking example](../../examples/viz_tracking.py) builds a branch Study with a `CenPos` center and a smoothed Bin3D density. With an open Database, its collected table and a snapshot-to-time mapping, replay the pinned measurements as follows.

```python
track = viz.GalaxyTrack.from_study(
    table, center="center", times=times_by_snapshot, volume="density"
)
for part in track.segments():
    movie = part.timeline(close, db=db)
    for pose, observation in viz.observe_timeline(movie, viz.view(close).integral()):
        print(pose.time, observation.image("values").units)
```

- `GalaxyTrack.from_sublink(tree, (99, 7), centers=centers, times=times_by_snapshot)` follows the main branch. Supply a mapping or callback keyed by **(snapshot, SubfindID)**. `GalaxyTrack.from_particles(trajectories, 42, times=times_by_snapshot)` selects one exact particle ID. A tracer can leave the galaxy.
- `track.timeline(close, sources)` accepts a mapping from snapshot number to measured scene or zero-argument loader. Pass `db=db` for pinned references. A live Study collects existing results and may decode them up front. Playback loads pinned volumes on demand. Preserve the database, files, input identities and physical times for replay.
- Coordinates are physical kpc and times are Gyr by default. Provide increasing times in snapshot order. Convert a time vector to Gyr before building a dictionary from its elements. Indexing a SimArray may drop the unit. Inspect `track.reasons` for absent targets. `segments(max_snapshot_gap=1)` also cuts between nonconsecutive snapshot numbers. A missing center is never extrapolated. With explicit constant `boxsize`, displacements are unwrapped by the shortest step per axis. This assumes motion below half a box between samples and matching periodic scenes or realigned coordinates.
- `track.path(close, frames=120)` samples poses only. By default the camera places the target at mid-depth. For a radial camera use e.g. `offset=(0, -6, 2), look_at=True`. Keep its distance inside the radial interval. `track.timeline(..., dissolve_frames=120)` creates a display sequence. Include each measured time explicitly when extracting science maps.

## Detector tiles and mesh inspection

For a measured volume `gas` with field `rho`, choose an observer in the same coordinates. This example writes two tiles, closes the file and continues with the remaining fourteen.

```python
sky = viz.Camera.panorama((0, 0, 0), (0, 0, 1), 20, (1024, 512))
lens = viz.Camera.fisheye((0, 0, 0), (0, 0, 1), 20, 512, fov=180)
request = viz.view(sky).integral("rho").coverage("rho")
job = viz.write_tiles("sky.h5", gas, request, tile_shape=(128, 256), max_tiles=2)
print(job.completed, job.total)
job = viz.write_tiles("sky.h5", gas, request, tile_shape=(128, 256), resume=True)
result = viz.read_tiles(job.path)
column = result.image("rho")
profile = viz.ray_profile(gas, sky, pixel=(512, 256), fields=["rho"])
plane = viz.mesh_slice(gas, sky, field="rho", depth="10 kpc")
```

`resolution`, `pixel`, `valid_pixels` and radial `solid_angle` use (x, y) order. Image arrays and `tile_shape` use (rows, columns). Use `sky.solid_angle.T` with an image. Panoramas cover 4π sr. The equisolid fisheye covers a hemisphere at 180° and the full sphere at 360°. Each intersecting rim pixel has one interior ray and its clipped solid angle. Excluded pixels have zero coverage, zero RGB, unit transmittance and NaN scientific values. Mask raw rays with `valid_pixels`.

Use a single writer on a trusted file. New writes require a new path. Resumption checks the View, layout and a content digest of the source, including fitted gradients and stars. A scan of input buffers is required per call. Tiling bounds detector memory while retaining the full source and index. Stellar footprints are distributed globally before tiling. Each tile is flushed before it is marked complete. This supports orderly interruption and readable partial files, with no guarantee of repair after HDF5 corruption. `viz.HDF5Storage(job.path.parent).read(job.as_ref())` verifies a completed file and returns the same Observation. Keep that version immutable.

`profile` gives entry and exit points, lengths, midpoint depths, samples and original values along one ray. Depth starts at the near endpoint. `plane.overlay(rgb, alpha=0.6)` draws sampled cell boundaries on a copy of a matching display image. Compare `method="cell"` with `"reconstructed"` or, for Voronoi data, `"idw"`. IDW is inverse distance weighting over nearby generators. It preserves constants but can bias linear fields and integrated mass. Use the original observation for quantitative projections.

### Browse a completed map

```python
cut = viz.read_tiles(job.path, fields=["rho"], region=(slice(80, 240), slice(96, 416)))
assert cut.pixel(2, 3) == (98, 83)
browser = viz.TileBrowser(job.path, "rho", max_side=512, cmap="magma")
browser.ax.figure.colorbar(browser.artist, ax=browser.ax)
```

Region slices use row and column order. Omit all options to read the original Observation. Select maps with `fields` or linear bands with `bands`. A TileWindow retains the full camera. Level zero gives exact samples. Level *n* shows the lower-left sample of each block of side 2ⁿ pixels, with truncated final blocks. Reopen level zero before measuring. A preview can miss narrow peaks.

Keep `browser` alive and use a Matplotlib interactive backend. Scroll to zoom at the cursor, or change the axes limits. The browser retains its initial color scale. Supply `vmin` and `vmax` to set an explicit range. `browser.window` holds the current preview. Call `browser.disconnect()` when finished. Keep the file unchanged while browsing. Each read validates tile completion and selects only the requested image data. HDF5 can still decode full storage chunks.

## Natural neighbors and DTFE

Use a point sampler to inspect a scalar field or a mass estimate. For a quantitative density map, supply the mass at each generator and build a conservative Cartesian volume. This periodic example covers one box. Summing the columns with the pixel area recovers the input mass in solar masses.

```python
import numpy as np
from pynbody.array import SimArray
from pynbodyext import viz

sites = np.random.default_rng(14).random((48, 3)) * [4, 3, 2]
gas = viz.VoronoiData.from_fields(
    sites, boxsize=(4, 3, 2),
    mass=SimArray(np.arange(1, 49), "Msol"),
    temp=SimArray(80 + 5 * sites[:, 1], "K"),
)
scene = viz.scene(gas)
cam = viz.Camera((2, 1.5, 1), (0, 0, 1), (4, 3), 2, (16, 12))
for method in ("natural_neighbor", "dtfe"):
    model = scene.interpolate(method=method, mass="mass")
    print(model.sample([[0, 1, 1], [4, 1, 1]]))
    plane = viz.mesh_slice(model, cam)
    cube = viz.resample(model, resolution=(16, 12, 8), name="rho")
    obs = viz.scene(cube).observe(viz.view(cam).integral("rho"))
    column = obs.image("rho")
    np.testing.assert_allclose(column.data.sum() * (4 / 16) * (3 / 12), 1176)
```

The first and last queries differ by one period and return the same density. The slice shows the point estimates, with original Voronoi generator labels for the outlines. The map below the projection step uses volume averages from the discrete mass remap. The [AGORA comparison](../../examples/viz_interpolation.py) illustrates the difference.

| Input | Meaning |
| --- | --- |
| `field="temp"` | Interpolate the supplied scalar at the sites. The default field is `rho`. A missing value with positive weight produces a missing sample. |
| `mass="mass"` | Infer density from the nonnegative site masses. Bare numerical masses use solar masses. Output units are Msol kpc⁻³. Supply one of field and mass. |
| `method="natural_neighbor"` | Sibson weights measure how much volume each original cell gives to the inserted query cell. Use `bounds=(lower_xyz, upper_xyz)` in kpc for a finite box. Clipping at a wall can affect affine precision. Mass estimates use the original clipped or periodic Voronoi cell volumes. |
| `method="dtfe"` | Interpolate linearly in Delaunay tetrahedra. Each site's effective volume is one quarter of the sum of incident tetrahedral volumes. The continuous mass-derived field integrates to the input mass. Outside a finite convex hull, point samples are NaN. Omit bounds. |
| `boxsize` on the source | Repeat the volume along all axes. Use a scalar or an xyz triple. Periodicity is explicit. Periodic images contribute to their original site. |

`model.site_volumes` and `model.site_values` expose the weights' volume scale and vertex values. `model.sample(xyz)` accepts a final dimension of three with physical lengths. Sampling ignores previously fitted gradients. Reuse the model for multiple slices or grids. A JointScene contributes its gas. Attach the stellar layer to the new grid separately for rendering.

### Conservative output

`viz.resample` accepts the prepared model or a source with interpolation settings. Choose a resolution or three physical edge vectors in xyz order. The result is ordinary VolumeData with a default column named `values`. With mass input, the default is conservative. The contribution of site j to voxel i is proportional to its interpolation weight there times voxel volume. Divide by the sum of these products for that site, then deposit its mass. A site missed by every voxel center deposits into its containing voxel. Empty voxels receive zero. Refine the grid to check local convergence, especially near the finite hull. The algorithm checks the total and raises when numerical range prevents a reliable remap.

Cover one complete period per axis, the full finite Sibson box, or the entire finite DTFE hull. A shifted periodic origin and unequal cell widths are supported. To crop, remap the full domain first and then read a subregion, or choose `conservative=False` for center samples without a mass guarantee. Arbitrary camera apertures and pixel-center quadrature can change the area integral. In the example the orthographic pixels align with the grid.

```python
measurement = viz.VoronoiMeasurement(("mass", "temp"), boxsize=(4, 3, 2))
dtfe_plan = viz.resample(measurement, method="dtfe", mass="mass", resolution=(16, 12, 8))
column_plan = dtfe_plan.smooth("100 pc").project(cam)
temp = viz.interpolate(gas, method="natural_neighbor", field="temp")
temperature_map = viz.mesh_slice(temp, cam).image
```

Apply the recipe to a gas selection using the matching physical coordinates and periods. The operation is recorded in the Calculator signature and yields a VolumePlan. Reuse VolumePost, ImagePost, a View or Database storage as for any measured grid. Saving the volume avoids serializing the runtime geometry.

For repeated sampling, construct one interpolator and reuse it with `sample`, `mesh_slice` and `resample`. Large periodic DTFE meshes are built in spatial blocks. Each block needs enough neighboring images to complete all incident tetrahedra. The C++ locator stores compact image indices and reconstructs corners during lookup. All generators and the final mesh still reside in memory. Sparse regions or ambiguous geometry can require larger neighborhoods or raise a geometry error.

Sibson interpolation uses the same three-dimensional overlap definition for dense neighborhoods and off-axis queries along a line of generators. The C++ path clips slabs directly when exactly one coordinate varies. Such a line supports periodic DTFE through its transverse images. In a finite box use natural neighbors with explicit bounds for a line, since the sites have no three-dimensional hull. The reference Sibson implementation is intended for small checks. See the [scaling benchmark](../../benchmarks/compare/viz_mesh_scaling.py).

### Reuse a mesh and stream a multi-field grid

Continue with the measured scene above. Use `method="dtfe"` to reuse the Delaunay tessellation and locator instead. Both methods compute one sparse weight matrix per batch for all selected columns.

```python
index = scene.prepare_mesh(method="natural_neighbor")
model = index.interpolate(fields={"T": "temp"}, masses={"rho": "mass"})
samples = model.sample([[0, 1, 1], [4, 1, 1]])
slices = viz.mesh_slices(model, cam)
cube = viz.resample(model, resolution=(16, 12, 8))

store = viz.HDF5Storage("grids")
ref = store.write_grid(model, resolution=(32, 24, 16), block_shape=(8, 8, 8))
crop = store.read(ref, fields=["rho"], region=(slice(0, 4), slice(4, 8), slice(0, 2)))
```

Map output names to input names, or supply a list of names to keep them. Each `fields` column uses point samples with its own units and missing values. Each `masses` column produces a density and defaults to a conservative grid. For a single channel, `model["T"]` reuses the same geometry. Pass the same selections to `viz.resample(measurement, ...)` for a replayable VolumePlan that can feed volume posts and Database measurements.

Retain the scene or `viz.prepare_mesh(gas, method="dtfe")` across calls. Use `index.with_fields(temp=new_temperature)` only for unchanged sites in the original order. Prepare a new mesh after a change of positions, ordering or box. Periodic DTFE construction accepts `workers=4` on first preparation. Each simultaneous block needs its own working memory. The default is one worker.

For a measured input, `viz.write_grid(path, model, ...)` writes a new file at an explicit path. The storage method shown above chooses the filename. Both return an ExternalFileRef. An xyz block bounds the output buffer and `batch_size` bounds the queries. A conservative write first sums each site's support over the entire domain, then fills the blocks and checks each total before publication. The default caches sparse rows in a temporary file alongside the output. Budget extra disk space for the weights or set `cache_weights=False` to recompute them. The source mesh, physical columns, axes and per-site totals remain in memory. A partial read produces a finite crop.

## Store large results

Reuse the CIC `density`, `plan` and `cam` from the composition example. Set `snapshot_gas` to an identified gas selection loaded from a snapshot. Choose bounds and camera coordinates for that snapshot. The [Database guide](../database/README.md) covers identities and discovery.

```python
from pynbodyext import Database

storage = viz.HDF5Storage("products", threshold_bytes=0)
with Database("analysis.sqlite", codec=storage) as db:
    ref = density.run(snapshot_gas).save(db, name="density")
    plan.run(snapshot_gas).save(db, name="projection")

with Database("analysis.sqlite", read_only=True, codec=storage) as db:
    print(db.describe(ref)["viz"]["fields"])
    for hit in db.observations.filter(field="column", method="cic"):
        print(hit.snapshot, hit.ref, hit.output_path)
    crop = viz.load(db, ref, fields=["values"],
                    region=(slice(1, 4), slice(None), slice(None)))
    again = viz.scene(db.fetch(ref)).project(cam)
```

Default storage is inline. HDF5Storage externalizes eligible results starting at 64 MiB by default. Zero in this example also moves small products. Use `storage.write(volume)` and `storage.read(ref)` for standalone files without SQL. For numeric arrays use one forward, unit-stride slice per dimension. Cartesian volumes also support field selection and preserve cropped edges. A crop loses periodicity. Images, Voronoi products and untiled observations are read in full. Completed tiled observations also accept fields and a region, returning a TileWindow.

Discovery uses metadata from newly saved or recovered results, including named Pipeline outputs. Use `viz.load(db, hit)` to read the selected output and `db.fetch(hit.ref)` to read the owning result. For an external Pipeline leaf, `viz.load(db, hit, region=...)` resolves the pinned output path and skips sibling files. `db.describe` works without the external files. Retain version references for historical results.

For a trusted recipe, `record = db.fetch(hit.ref)` preserves the signature without invoking calculator constructors. Explicitly call `CalculatorBase.from_signature(record.provenance.calculator_signature_text)` from `pynbodyext.calculate` to rebuild it. To try a different camera on stored data, save the source volume separately and call `viz.scene(viz.load(db, volume_hit)).observe(new_view)`. Changes to display settings only need the saved linear bands.

Use a trusted, dedicated directory. Each save writes a new file. Back up all versions alongside the database and reopen with the same absolute directory. Files can outlive a failed save or a removed row. No files are deleted automatically. Reads check size and SHA-256, including a full scan on partial reads. For immutable trusted files, `verify_checksum=False` avoids the scan and gives up detection of same-size changes. SQLAlchemy is optional for array and scene work.
