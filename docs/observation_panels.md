# Compare measured maps and inspect a sightline

[简体中文](observation_panels.zh-CN.md) · [Visualization guide](../pynbodyext/viz/README.md) · [Detector physics](volume_rendering.md)

`viz.panels` draws scalar maps that have already been measured. The returned `PanelGrid` gives access to the figure and a `Panel` for each panel ID. Selecting an existing field, changing colours or adding annotations leaves the observation and calculator signature unchanged. A ray query needs the original measured volume and traces just the selected sightline.

## Draw a rotating disc and inspect a gas column

This synthetic example uses kpc coordinates and an orthographic camera looking along +z. The two maps show integrated density and density-weighted temperature. Both screen velocity components use the same density weighting. The third axes shows local density at cell midpoints along a ray. The assertion compares it with the original three-dimensional array.

```python
import numpy as np
import matplotlib.pyplot as plt
from pynbodyext import viz

shape = (40, 32, 16)
edges = tuple(np.arange(n + 1) - n / 2 for n in shape)
x, y, z = np.indices(shape) + 0.5 - np.array(shape)[:, None, None, None] / 2
rho = 1e7 * np.exp(-(x*x + y*y) / 90 - z*z / 8)
gas = viz.grid(
    {"rho": rho, "T": 1e4 + 300*z*z + 20*x*x, "vx": -6*y, "vy": 6*x},
    axes=("x", "y", "z"),
    edges=edges,
    units={"rho": "Msol kpc^-3", "T": "K", "vx": "km s^-1", "vy": "km s^-1"},
)
cam = viz.Camera((0, 0, 0), (0, 0, 1), (40, 32), 16, (40, 32), north=(0, 1, 0))
request = viz.view(cam).integral("rho", name="column")
for field in ("T", "vx", "vy"):
    request = request.mean(field, weight="rho", name=field)
obs = viz.scene(gas).observe(request)

fig, (a, b, trace) = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
grid = viz.panels(
    obs,
    fields=["column", "T"],
    axes={"column": a, "T": b},
    styles={"column": {"cmap": "magma", "norm": "log"}, "T": "viridis"},
)
column = grid["column"]
bar = column.scalebar("5 kpc", frameon=True)
bar.patch.set_facecolor("#202637")
column.text("z = 0")
column.aperture("7 kpc", linestyle="--")
column.vectors("vx", "vy", step=4)
grid["T"].contour("column", levels=[1e7], colors="white")
a.set_title("Gas surface density")
b.set_title("Density-weighted temperature")
link = grid.link_ray(gas, field="rho", pixel=(25, 17), ax=trace)
np.testing.assert_allclose(link.profile.samples["rho"], rho[25, 17, :])
fig.canvas.draw()
```

Use `fig.savefig("disc.png", dpi=160)` for a static figure. For an interactive Matplotlib backend keep `link` alive and call `plt.show()` after adding layers. Left-click either map to update the markers and profile. `link.select((x, y))` performs the same query without a GUI and returns a `RayProfile`. Its `samples` are midpoint samples and `cell_values` are original cell values. Use the same measured volume and frame as the observation. The image alone cannot prove that a supplied volume is the original one.

## Place markers and show projected flows

The following lines continue the disc example. Disconnecting removes the click handler and keeps the last profile visible.

```python
column.particles([[3, 2, 1], [-5, -3, 0]], s=12, color="cyan")
column.halos([[-5, -3, 0]], [1.4], edgecolor="cyan")
grid["T"].streamlines("vx", "vy", density=0.45, linewidth=0.6)
fig.canvas.draw()
link.disconnect()
```

- `text` positions default to axes fractions. `aperture` takes a detector centre and radius. Bare lengths for `aperture` and `scalebar` use the image axes' unit. Both axes need explicit edges and the same physical length unit.
- `particles` and `halos` take world coordinates of shape `(n, 3)`. Give one radius per halo. Bare positions and halo radii are in kpc. Only centres inside the camera depth and visible detector rectangle are plotted. Supply any periodic copies explicitly.
- `vectors(u, v)` and `streamlines(u, v)` take screen components. Supply a third field to project Cartesian components onto the camera's horizontal and vertical axes. Use aligned velocity or magnetic maps with common weighting and sample support. Values convert to the first component's unit. Arrow spacing is in pixels. Streamlines require a uniform grid and describe the projected field. They do not follow individual gas parcels.
- Physical layers and vector overlays require orthographic geometry. Text, registered contours and ray queries also work on wide detectors. In a named mapping of `ImageData`, pass `camera=cam` for world layers or queries. The adapter checks edges and units. Supplying the camera asserts the original orientation and origin. For an `Observation` the recorded camera is authoritative.
- Use `grid.axes[name]` or `grid[name].artist` for Matplotlib customization. Uneven bins use `pcolormesh`.

## Put a large map beside two details

Reuse `obs` from the disc example. Repeating `"main"` in `mosaic` spans two
rows. Assigning `"column"` to three panel IDs in `fields` gives each view its
own limits. The right panels magnify existing pixels without tracing new rays.

```python
maps = viz.panels(
    obs,
    fields={"main": "column", "A": "column", "B": "column"},
    mosaic=[["main", "A"], ["main", "B"], ["bar", "bar"]],
    gridspec_kw={"width_ratios": [2, 1], "height_ratios": [1, 1, 0.07]},
    figsize=(11, 7),
    shared=True,
    cbar_axes={"main": "bar"},
    style={"cmap": "magma", "norm": "log"},
)
for name, bounds in {"A": (2, 12, -4, 4), "B": (-12, -2, -4, 4)}.items():
    maps["main"].box(bounds)
    maps[name].ax.set(xlim=bounds[:2], ylim=bounds[2:])
assert set(maps.axes) == {"main", "A", "B"}
assert maps.colorbars["A"] is maps.colorbars["main"]
assert maps.colorbars["B"].orientation == "horizontal"
maps.figure.canvas.draw()
```

The same layout options work with [`plot.panels.draw`](../pynbodyext/plot/README.md).
Choose one of `ncols` for a regular grid, `mosaic` for spans or `axes` for
existing Matplotlib axes.

- Each repeated ID must fill a rectangle. Use `"."` for an empty cell. For
  single-character IDs, `"AB;AC"` or `"AB\nAC"` describes two rows. Match the
  layout names to the selected panels and named colour bars. Omitting `fields`
  selects every available map.
- Both automatic layouts accept `figsize` and `gridspec_kw`. Pass column and
  row ratios, `wspace` or `hspace` there. Setting any of `left`, `right`, `top`
  or `bottom` switches from constrained layout to manual margins. Images keep
  equal axis scales. For exact alignment, include the gap between the details
  in the main panel height as in [panel_mosaic.py](../examples/panel_mosaic.py).
- `cbar_axes` assigns a slot by any panel ID in a scale group. Give each
  group one distinct slot or let it place its bar automatically. Wide slots
  produce horizontal bars, all others vertical bars. Access the bar axes
  through `maps.colorbars["main"].ax`. With manual margins, reserve a slot
  for groups spanning nonadjacent panels so the automatic bar does not
  overlap another map. To disable bars, omit `cbar_axes` and pass `colorbar=False`.

For a hand-built layout, pass an independent colour-bar axis from the same
figure. It must have its own x and y limits.

```python
fig, (image_ax, cax) = plt.subplots(1, 2, width_ratios=(20, 1), layout="constrained")
custom = viz.panels(
    obs, fields=["column"], axes={"column": image_ax}, cbar_axes={"column": cax},
)
assert custom.colorbars["column"].ax is cax
```

Alternatively, pass `axes={"column": image_ax, "bar": cax}` and
`cbar_axes={"column": "bar"}`. With `axes`, set figure size and spacing when
creating the Matplotlib figure.

## Compare fields in a common unit

Use one style and `shared=True` for comparable fields. The first map determines the unit unless you set `unit`. A shared bar uses the converted values of all displayed fields. A logarithmic normalization uses only finite positive values when deriving limits. Missing and explicit units cannot be mixed.

```python
a = viz.ImageData(np.array([[10., 20.], [40., 30.]]), units="km s^-1")
b = viz.ImageData(np.array([[15000., 35000.], [25000., 50000.]]), units="m s^-1")
comparison = viz.panels(
    {"early": a, "late": b},
    shared=True,
    unit="km s^-1",
    style={"cmap": "viridis", "norm": "log"},
)
assert comparison["early"].artist.norm is comparison["late"].artist.norm
np.testing.assert_allclose(comparison["late"].image.data[0, 0], 15.)
```

## Group panels and compare a crop with a new measurement

Use panel IDs to show the same field twice. Here the two panels share one
colour bar. A `styles` or `units` entry for either member applies to the whole
group. Conflicting settings or overlapping groups raise before drawing.
Ungrouped panels have their own scales. For a two-epoch example that draws
directly from arrays wrapped as `ImageData`, see [imaging_panels.py](../examples/imaging_panels.py).

```python
pair = viz.panels(
    obs, fields={"crop": "column", "fine": "column"},
    scale_groups=[("crop", "fine")], styles={"crop": {"norm": "log"}},
)
assert pair.colorbars["crop"] is pair.colorbars["fine"]
pair.colorbars["crop"].set_label("Column density")
roi = (2, 10, -6, 2)
for key in ("crop", "fine"):
    p = pair[key]
    p.labels(x="x [kpc]", y="y [kpc]")
    p.ticks(direction="in", top=True, right=True)
    p.scalebar("5 kpc")
    p.aperture("1 kpc", center=(0, 0))
    p.box((-8, -4, -6, -2), edgecolor="cyan")

placement = (.04, .62, .34, .34)
crop = pair["crop"].inset(roi, bounds=placement, indicator=True)
detail = viz.scene(gas).observe(request.subview(roi, resolution=(80, 80)))
fine = pair["fine"].inset(roi, bounds=placement, detail=detail, indicator=True)
assert fine.image.shape == (80, 80)
```

The crop retains the original 1 kpc pixels. The new detector samples every
100 pc across the same 8 kpc square. Finer sampling cannot recover structure
below the source grid. Use the same source and frame. The adapter checks the
measurement definition, camera orientation, depth and footprint. Detached
observations cannot verify source identity.

`bounds` gives left, bottom, width and height in parent axes fractions.
Pass `ax=` instead for an existing independent axes. Use `fine.indicator` for
the rectangle and connector handles. A new detector uses local coordinates
centred on the region. The indicator stays in parent coordinates. Only
orthographic cameras support `subview`. Bare lengths there are in kpc.
For text, select `coords="axes"`, `"figure"`, `"data"` or `"pixel"`. Pixel
indices are integer `(x, y)`. Without explicit edges their centres are at
`(x + 0.5, y + 0.5)`. For the older standalone display convention, pass
`extent=(-0.5, nx-0.5, -0.5, ny-0.5)` to `image.display.imshow`.

## Link a cropped preview to the full detector

Reuse the example's `gas` and `request`. HDF5 slices are in row, column order. The sampled preview retains the global detector geometry.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "maps.h5"
    viz.write_tiles(path, gas, request, tile_shape=(8, 8))
    window = viz.read_tiles(
        path, fields=["column"], region=(slice(6, 23), slice(9, 33)), level=1
    )
preview = viz.panels(window, style={"cmap": "inferno", "norm": "log"})
probe = preview.link_ray(gas, field="rho", pixel=(3, 2))
assert probe.detector_pixel == (15, 10)
np.testing.assert_allclose(probe.profile.samples["rho"], rho[15, 10, :])
probe.disconnect()
```

At level one each displayed block uses its lower-left sample with stride two. `probe.pixel` is the local display index and `probe.detector_pixel` identifies the corresponding full-resolution ray. The cross marks the actual sample centre. Read level zero or use the original measurements for quantitative work. If a selected window contains only linear render bands, `panels` draws those bands individually.
