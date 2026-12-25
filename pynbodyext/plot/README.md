# Matplotlib figures and merger trees

[简体中文](README.zh-CN.md) · [Package map](../README.md) · [Numerical imaging](../imaging/README.md) · [Maintenance](AGENTS.md)

For a scalar map, [image.display.draw()](image/README.md) chooses an artist
from the pixel edges. [plot.panels.draw](panels/layout.py) accepts named
`ImageData` maps and `RGBImage` colour images in the same grid. Use
[viz.panels](../viz/README.md) with an observation or tile window for
camera registration and world coordinates.

To compare several registered fields **on one axes**, use
[plot.panels.partition](panels/partition.py) or `viz.partition`. Supply a
top-to-bottom region template or full-resolution labels in `[y, x]` order.
Each layer retains a scalar artist. Place its colour bar with `bounds=` or
`cax=`. The [panel guide](../../docs/observation_panels.md) covers both
options and the [box example](../../examples/box_plot.py) combines four maps.

Use `fields={"left": "T", "right": "T"}` to draw one field twice with
independent artists. This works with both grids and partitions. With
`shared=True`, compatible scalar images use the first field's unit for display.
Conversions use double precision so large `float32` values survive a change
of unit. Overflow raises an error. The original measurements keep their
values and units. Repeated panels in one scale group reuse the same converted
image. Each panel still contributes its finite pixels to the group's
percentiles. NaNs and infinities stay out of automatic limits.

## Compare a map with its PSF convolution

The panels share a logarithmic scale and a colour bar. The inset shows part of
the original map at the same scale. You can customise the returned Matplotlib
objects through `grid.figure`, `grid.axes`, `panel.ax`, `panel.artist` and
`child.indicator`.

```python
import numpy as np
from pynbodyext.imaging.image import ImageData
from pynbodyext.plot.panels import draw

y, x = np.mgrid[-40:40, -60:60] + 0.5
column = ImageData(
    np.exp(-(x*x + y*y) / 200), extent=(-6, 6, -4, 4),
    x_units="kpc", y_units="kpc", units="Msol kpc^-2",
)
images = {"raw": column, "blurred": column.psf(fwhm="1 kpc")}
grid = draw(
    images,
    ncols=2, scale_groups=[("raw", "blurred")],
    style={"cmap": "magma", "norm": "log"},
)
panel = grid["raw"]
panel.labels(x="x [kpc]", y="y [kpc]", title="Column density")
panel.ticks(direction="in", top=True, right=True)
panel.scalebar("2 kpc")
panel.aperture("1 kpc")
panel.text("A", at=(0.05, 0.95))
panel.box((-4, -3, -1, 1))
child = panel.inset((1, 3, -1, 1), bounds=(0.62, 0.58, 0.32, 0.36), indicator=True)
grid.colorbars["raw"].set_label("Surface density [Msol / kpc²]")
assert grid.colorbars["raw"] is grid.colorbars["blurred"]
assert child.artist.norm is panel.artist.norm
grid.figure.canvas.draw()
```

## Link two apertures across existing axes

The left panel shows a scalar map. The right panel magnifies the same
centre in a synthetic RGBA image. Both axes use kpc, so each circle marks
a radius of 1 kpc even though they have different sizes on the page.

```python
import numpy as np
import matplotlib.pyplot as plt
from pynbodyext.imaging.image import ImageData
from pynbodyext.plot.panels import RGBImage, draw

y, x = np.mgrid[-40:40, -40:40] + 0.5
flux = np.exp(-(x*x + y*y) / 180)
rgba = np.dstack((flux, flux**2, np.sqrt(flux), np.ones_like(flux)))
frame = {"extent": (-4, 4, -4, 4), "x_units": "kpc", "y_units": "kpc"}
fig, (left, right) = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
right.set(xlim=(-2, 2), ylim=(-2, 2))
pair = draw(
    {
        "flux": ImageData(flux, **frame),
        "colour": RGBImage(np.round(255 * rgba).astype(np.uint8), **frame),
    },
    axes={"flux": left, "colour": right}, colorbar=False,
)
first = pair["flux"].aperture("1 kpc", edgecolor="orange")
second = pair["colour"].aperture("1 kpc", edgecolor="orange")
links = pair.connect(first, second, mode="tangent", color="orange", linewidth=1)
pair["colour"].scalebar("1 kpc")
fig.canvas.draw()
```

`connect` infers external tangents for two circles and facing corners for
two rectangles from `box`. Both marks must belong to different axes in the
same grid. The two returned artists update on redraw and each supports
`remove()`. To link different viewing angles, locate the feature in each
projection separately. See [zoom_panels.py](../../examples/zoom_panels.py).

`RGBImage` takes a uniform `(ny, nx, 3)` or `(ny, nx, 4)` array of `uint8`
or finite floats in `[0, 1]`. Use it with regular grids, `mosaic` or `axes`.
The supplied colours pass through directly. Reserve `styles`, `units`,
`scale_groups` and `cbar_axes` for scalar maps. An RGB panel can still
display annotations and an `inset` of its pixels.

## Place a shared colour bar below a mosaic

Reuse `images` above. Let the full map span two rows on the left. The right
panels show the same region before and after convolution. Name the colour-bar
slot once for the group. A wide slot gives a horizontal bar.

```python
detail = draw(
    images,
    fields={"main": "raw", "A": "raw", "B": "blurred"},
    mosaic=[["main", "A"], ["main", "B"], ["bar", "bar"]],
    gridspec_kw={"width_ratios": [2, 1], "height_ratios": [1, 1, 0.08]},
    shared=True,
    cbar_axes={"A": "bar"},
    figsize=(11, 6),
)
for key in ("A", "B"):
    detail[key].ax.set(xlim=(-3, 3), ylim=(-2, 2))
assert detail.colorbars["A"] is detail.colorbars["B"]
detail.figure.canvas.draw()
```

The [panel guide](../../docs/observation_panels.md) shows how to reserve
colour-bar axes in an existing figure. See [panel_mosaic.py](../../examples/panel_mosaic.py)
for a synthetic disc with aligned outer edges.

| Task | Options |
| --- | --- |
| Arrange panels | Choose `ncols` for regular grids or `mosaic` for rectangular spans and `"."` for empty cells. Both accept `figsize` and `gridspec_kw`. |
| Reuse a field or supply axes | `fields={"left": "raw", "right": "raw"}` assigns distinct panel IDs. Use `axes={"left": ax1, "right": ax2}` for existing axes in one figure. Omit `ncols`, `mosaic`, `figsize` and `gridspec_kw` in that case. |
| Compare several quantities | [Scale groups](panels/scales.py) list scalar panel IDs. Specify `styles` and `units` by panel ID, once per group. Omitted scalar panels keep independent scales. Use `shared=True` for a single group covering all scalar panels. A common colour scale does not establish spatial alignment. |
| Annotate a map | [Panel layers](panels/layers.py) accept `text` coordinates in `"axes"` or `"figure"` fractions, `"data"` coordinates or `"pixel"` indices `(x, y)`. Physical apertures and scale bars need matching length units on both axes. |
| Magnify measured pixels | [inset](panels/insets.py) takes `(xmin, xmax, ymin, ymax)` in parent data coordinates. `bounds` specifies `(left, bottom, width, height)` in parent axes fractions. Use `ax=` for an existing independent axes in the same figure. |
| Measure finer detail | For an orthographic observation, run `detail = scene.observe(request.subview(roi, resolution=(400, 200)))` on the same scene. Pass `detail=detail` to a `viz.panels` panel's `inset`. The indicator marks the footprint in the parent, while the detail uses its own local coordinates. |

[Image processing](../imaging/README.md) owns the arrays, PSF and volume
rendering. A figure resize or an inset made from existing pixels does not change
the scientific measurement.

## Merger trees

Given a `SubLinkTree` or `StoredTree`, select the root by its snapshot number
and its `SubfindID` within that snapshot.

```python
from pynbodyext.plot.merger_tree import layout_merger_tree, plot_merger_tree

root = (99, 7)
layout = layout_merger_tree(tree, root=root)
print(layout.main_branch)
ax = plot_merger_tree(tree, root=root, labels=True)
```

The [tree layout](merger_tree.py) assigns horizontal width by leaf count and
preserves snapshot spacing vertically. Dashed edges skip at least one
intermediate snapshot. Use `layout_merger_tree` alone for coordinates or the main branch.
