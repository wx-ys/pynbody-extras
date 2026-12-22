# Visualize simulations and arrays

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Volume physics](../../docs/volume_rendering.md)

Use `from pynbodyext import viz`. A scene wraps a selected source. With a measurement it computes immediately. With a Calculator it builds another Calculator that supports signatures, cache reuse and replay. The source stays available as `scene.source`.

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

For a cell plane, use `viz.scene(density).slice("z", 1)`. For a gas volume with stellar emission, wrap a measured VolumeData or VoronoiVolume and a StellarLayer in `viz.scene(viz.JointScene(gas_volume, stars))`. The stars contribute to the render while scalar maps describe only the gas. CameraPath and VolumeSequence accept the same `Renderable` protocol for measured sources. EvolutionFrame records time and blend information. A cross-dissolve is for display only.

See the [AGORA example](../../examples/viz_observation.py) for a complete workflow using real Voronoi generators, a velocity transfer function, two ImagePost recipes and read-only replay.

## Share rays and move through time

`viz.scene(volume).observe(request, batch_size=1024)` traces at most 1,024 rays at a time. The default is 4,096. Multiple maps and RGB share the ordered cell segments in each batch. A compiled reducer accumulates ordinary scalar integrals, means and coverage together. The NumPy path uses the same geometry. Reconstructed Voronoi fields use their exact piecewise moments for scientific maps and midpoint samples for the transfer function. Gas opacity and stellar emission affect only the render. Bound calculators use automatic batching and keep the original View signature.

The [moving camera example](../../examples/viz_timeline.py) runs without simulation files. To use the earlier camera and request on a series, provide three zero-argument loaders returning measured scenes with matching `rho` and `temp` fields in a shared physical coordinate frame. A loader can return `viz.scene(viz.load(db, ref))` for an open database and a pinned reference. Capture each reference separately in the loader.

```python
from pynbody.array import SimArray
from pynbodyext import viz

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
- With loaders, the moving view keeps at most the two contributing scenes. Fixed camera and transfer can reuse linear images. Use `movie.render(lambda sample: tf)` for per-sample transfer settings. The callback runs once for both sides. Recompute camera-dependent fields such as line-of-sight velocity when changing orientation.
- `series.render(path, tf, times=...)` directly streams the same display frames. `series.render(cam, tf)` keeps the camera fixed. `path.render(scene, tf)` keeps the volume fixed. CameraPath and EvolutionFrame keep their existing storage formats. Keep the pinned input list separately for replay.

## Store large results

Use an identified input such as a gas selection loaded from a snapshot. Choose bounds and camera coordinates for that snapshot. The [Database guide](../database/README.md) covers identities and discovery.

```python
from pynbodyext import Database

storage = viz.HDF5Storage("products", threshold_bytes=0)
with Database("analysis.sqlite", codec=storage) as db:
    ref = density.run(gas).save(db, name="density")
    plan.run(gas).save(db, name="projection")

with Database("analysis.sqlite", read_only=True, codec=storage) as db:
    print(db.describe(ref)["viz"]["fields"])
    for hit in db.observations.filter(field="column", method="cic"):
        print(hit.snapshot, hit.ref, hit.output_path)
    crop = viz.load(db, ref, fields=["values"],
                    region=(slice(1, 4), slice(None), slice(None)))
    again = viz.scene(db.fetch(ref)).project(cam)
```

Default storage is inline. HDF5Storage externalizes eligible results starting at 64 MiB by default. Zero in this example also moves small products. Use `storage.write(volume)` and `storage.read(ref)` for standalone files without SQL. For numeric arrays use one forward, unit-stride slice per dimension. Cartesian volumes also support field selection and preserve cropped edges. A crop loses periodicity. Images, Voronoi products and observations are read in full.

Discovery uses metadata from newly saved or recovered results, including named Pipeline outputs. Use `viz.load(db, hit)` to read the selected output and `db.fetch(hit.ref)` to read the owning result. For an external Pipeline leaf, `viz.load(db, hit, region=...)` resolves the pinned output path and skips sibling files. `db.describe` works without the external files. Retain version references for historical results.

For a trusted recipe, `record = db.fetch(hit.ref)` preserves the signature without invoking calculator constructors. Explicitly call `CalculatorBase.from_signature(record.provenance.calculator_signature_text)` from `pynbodyext.calculate` to rebuild it. To try a different camera on stored data, save the source volume separately and call `viz.scene(viz.load(db, volume_hit)).observe(new_view)`. Changes to display settings only need the saved linear bands.

Use a trusted, dedicated directory. Each save writes a new file. Back up all versions alongside the database and reopen with the same absolute directory. Files can outlive a failed save or a removed row. No files are deleted automatically. Reads check size and SHA-256, including a full scan on partial reads. For immutable trusted files, `verify_checksum=False` avoids the scan and gives up detection of same-size changes. SQLAlchemy is optional for array and scene work.
