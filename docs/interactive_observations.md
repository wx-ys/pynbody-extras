# Explore a volume and reproduce a view

[简体中文](interactive_observations.zh-CN.md) · [Scene and camera guide](../pynbodyext/viz/README.md) · [Runnable spiral disc](../examples/viz_explore.py)

Use `viz.explore(source, view)` to move a camera, inspect a ray and save a choice of viewpoint. Use `viewer.observe()` to measure that pose at the requested detector resolution. Run the [disc example](../examples/viz_explore.py) from the repository root. It builds a synthetic rotating disc in memory and links surface density to a density-weighted velocity map. No snapshot or GPU is required.

```sh
uv run --no-sync python examples/viz_explore.py
uv run --no-sync python examples/viz_explore.py --output disc.png --recipe view.json
uv run --no-sync python examples/viz_explore.py --replay view.json --output replay.png
```

Use a Matplotlib GUI backend for the first command. The other two run with Agg. To save your own interactive pose, pass just `--recipe view.json` and close the window when ready. The example saves the velocity session and rebuilds the density view from its camera.

On systems with a legacy default encoding such as Windows GBK, this script starts the same Python interpreter in UTF-8 mode before loading pynbody 2.8's configuration. The setting is local to this command. For the Python snippets below or other scripts on such systems, start Python with `uv run --no-sync python -X utf8` or set `$env:PYTHONUTF8 = "1"` in PowerShell before starting Python.

## Check a result by hand

Run these Python blocks in order. Each ray through the initial cube sees four 1 kpc segments. Densities 1, 2, 3 and 4 yield a column of 10 solar masses per square kpc. The velocities along the initial camera are 0, 10, 20 and 30 km/s. The density-weighted mean is 20 km/s.

```python
import numpy as np
from pynbodyext import viz

z = np.indices((4, 4, 4))[2]
cube = viz.grid(
    {"rho": 1.0 + z, "vx": np.full_like(z, 7.0), "vy": 0.0*z, "vz": 10.0*z},
    axes=("x", "y", "z"), edges=(np.arange(5) - 2.0,) * 3,
    units={"rho": "Msol kpc^-3", "vx": "km s^-1", "vy": "km s^-1", "vz": "km s^-1"},
)
scene = viz.scene(cube)
cam = viz.Camera((0, 0, 0), (0, 0, 1), 4, 4, 32)
request = (viz.view(cam).vector("v", components=("vx", "vy", "vz"))
           .integral("rho", name="column")
           .mean("v.los", weight="rho", name="speed"))
v = viz.explore(scene, request, field="speed", preview_size=12)
assert v.preview().shape == (12, 12)
obs = v.observe()
np.testing.assert_allclose(obs.image("column").data, 10)
np.testing.assert_allclose(obs.image("speed").data, 20)
assert obs.image("speed").shape == (32, 32)
```

The [vector declaration](vector_views.md) follows the camera. Positive line-of-sight values point from near to far. The two transverse components are `v.horizontal` and `v.vertical`. Projection precedes the weighted statistic. Remove any bulk motion in the input frame first. A scalar velocity projected earlier stays fixed. Vector components currently require piecewise constant samples.

## Move the camera

Call `v.show()` to open a window. Use `v.show(ax=ax, colorbar=False)` to embed it into an existing figure. Keep the viewer alive, turn off toolbar pan and zoom, and place the pointer over the image for keyboard controls.

| Interaction | Python equivalent | Effect |
| --- | --- | --- |
| Left drag | `v.rotate(15, -10)` | Yaw then pitch, in degrees |
| Shift + drag | `v.pan("250 pc", 0)` | Translate in the detector plane, bare lengths in kpc |
| Wheel | `v.zoom(2)` | Halve the span. A panorama always covers the full sky. |
| Double click | `v.focus((16, 16))` | Select the midpoint of the first segment with the highest positive density |
| `[` or `]` | `v.show_field("column")` | Cycle outputs and reset field-dependent limits |
| `t` | `v.lock_colors()` | Freeze scalar limits. Press again for automatic bounds or call `v.set_colormap("viridis")` without limits. |
| `b` | `v.show_rgb(white=1)` | Show a requested render, if present |
| `0` | `v.home()` | Restore the original camera while retaining style |

Pass a measured Cartesian, leaf, Voronoi or joint volume, directly or in a scene. Keep inputs unchanged during the session. A detached 2D image lacks the data for a new viewing direction. The title shows the current resolution and whether the map is a preview. The viewer times synchronous measurements and adjusts the next preview's longest side up to `preview_size`. The default target of 20 frames/s is a budget. A GUI timer requests full resolution after about 240 ms of inactivity. Use `v.refine()` to do this explicitly on a static backend. A full draw can take time and block the UI.

Changing colours or switching among requested outputs reuses the current measurement. Moving the camera invalidates it. Treat session images as read-only. Copy `.data` before editing. For scientific analysis or storage use `v.observe()` or bind `v.view` to the existing calculation workflow. Close the window or call `v.disconnect()` to release callbacks and leave any linked group.

## Inspect a physical point

```python
pixel = (16, 16)
ray = v.inspect(pixel, field="rho")
np.testing.assert_allclose(ray.depth, [0.5, 1.5, 2.5, 3.5])
hit = v.focus(pixel, method="first_surface", threshold="3 Msol kpc^-3")
np.testing.assert_allclose(hit, [0.0625, 0.0625, 0.0])
v.home()
```

A pixel is a zero-based `(x, y)` on the **full** detector. Arrays use `[y, x]`. Set `focus_field` when your nonnegative density has another name. `weighted_depth` weights segment midpoints by field times path length. `first_surface` selects the entry of the first finite segment at or above the threshold. Use `depth="1 kpc"` to choose a distance from the near face explicitly, including for gradient-reconstructed fields. An empty automatic selection returns `None` and leaves the pose unchanged. Orthographic selection recentres the slab. A radial lens turns about the observer.

## Compare two measurements

```python
column, speed = obs.image("column"), obs.image("speed")
limit = viz.color_limits(speed, scale="symmetric")
v.set_colormap("RdBu_r", scale="symmetric", limits=limit)
pair = viz.bivariate(column, speed, xscale="log", yscale="symmetric")
assert pair.rgba.shape == (32, 32, 4)
# pair.display() draws the map and a two-axis key.
```

`color_limits(a, b, ...)` pools finite pixels after conversion to the first map's units. It uses the 1st and 99th percentiles by default. Log scales omit nonpositive samples. Symmetric limits centre on zero. For comparisons across poses, fix limits from **full** maps and keep units consistent. A lock taken during a preview uses those preview pixels.

`bivariate` checks compatible pixel edges. Supply maps from the same physical viewpoint. The first sets brightness, the second sets hue. A `[ny, nx, 3 or 4]` lookup table in [0, 1] can replace the named palette. Invalid pairs are transparent. Supply explicit bounds for empty maps. The RGBA array is for display only.

## Link, bookmark and replay

```python
other = viz.explore(scene, viz.view(cam).integral("rho"), resolution=16)
group = viz.link(v, other)
v.record()
v.bookmark("start", pixel=pixel)
v.rotate(90)
v.bookmark("side")
v.stop()
np.testing.assert_allclose(v.camera.normal, other.camera.normal)
np.testing.assert_allclose(v.observe().image("speed").data, 7, atol=1e-12)
recipe = v.export_recipe()  # Pass a path to also write UTF-8 JSON.
copy = viz.replay(recipe, source=scene)
np.testing.assert_allclose(copy.observe().image("speed").data, 7, atol=1e-12)
assert copy.restore("start").pixel == pixel
path = copy.camera_path(frames=12)
group.disconnect()
```

- Use one group per viewer in a common world frame. By default the first camera shares orientation, centre and width. Use `sync=("orientation", "center")` across different lenses. Each detector keeps its resolution, fields and colours.
- A bookmark can include original `particle_ids` and a pixel. These are annotations. Reapply the IDs to the matching snapshot yourself. Recording captures camera and style changes in elapsed interaction seconds. Iterate `copy.playback()` to apply the states without waiting. `camera_path` interpolates poses only. Choose simulation times separately.
- Version 1 JSON includes the home camera, controls, current settings, events and bookmarks. For in-memory data, supply the same source and frame on replay. The recipe has no data fingerprint or embedded samples. For a pinned saved result use `viz.explore(ref, request, db=db)` and `viz.replay(recipe, db=db)` with its owning database. The backend is selected at runtime.

## Choose a preview method

[Spatial samples and SPH](particle_previews.md) cover reproducible particle subsets and shared neighbourhoods. Use [first threshold surfaces](threshold_surfaces.md) for a complete entry-depth map. For an orthographic peak-depth output, `v.shade()` adds relief. A rendered view also supports `v.rgb(white=2)` for linear highlights above one. Matplotlib clips RGB to the display range.

[Particle previews, lighting and HDR](preview_effects.md) have optional WebGPU paths. The explorer's `backend` applies to lighting and HDR. Particle projection is a separate `viz.particle_preview` call. Scientific observation and focus always use the existing measurement path. Start with NumPy. Compare devices with the [preview benchmark](../benchmarks/compare/viz_preview.py) on representative inputs.
