"""Figure layout, grouped colour scales and inset geometry on detached maps."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import QuadMesh
from pynbody.array import SimArray

from pynbodyext.plot.image import ImageData


@pytest.fixture(autouse=True)
def close_plots():
    before = set(plt.get_fignums())
    yield
    for f in set(plt.get_fignums()) - before:
        plt.close(f)


def test_plot_only_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import matplotlib
matplotlib.use("Agg")
from pynbodyext.plot.panels import draw
from pynbodyext.plot.image import ImageData
draw({"x": ImageData([[1.]])}).figure.canvas.draw()
assert not {"pynbodyext.calculate", "pynbodyext.viz", "sqlalchemy"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_groups_convert_each_context_and_bind_real_artist():
    from pynbodyext.plot.panels import draw

    images = {
        "a": ImageData([[2.0]], units="kpc a h^-1", conversion_context={"a": 0.25, "h": 0.5}),
        "b": ImageData([[3.0]], units="kpc a h^-1", conversion_context={"a": 1.0, "h": 0.5}),
        "v0": ImageData([[1.0]], units="km s^-1"),
        "v1": ImageData([[2000.0]], units="m s^-1"),
    }
    grid = draw(
        images,
        ncols=2,
        scale_groups=[("a", "b"), ("v0", "v1")],
        styles={"a": {"cmap": "magma", "norm": "log"}, "v1": "inferno"},
        units={"b": "kpc"},
    )
    grid.figure.canvas.draw()
    assert len(grid.figure.axes) == 6
    assert grid["a"].artist.norm is grid["b"].artist.norm
    assert grid["a"].artist.get_cmap() is grid["b"].artist.get_cmap()
    assert grid["a"].artist.get_clim() == (1, 6)
    assert grid["v0"].artist.get_clim() == (1, 2)
    assert grid["v1"].artist.get_cmap().name == "inferno"
    assert grid.colorbars["a"] is grid.colorbars["b"]
    assert grid.colorbars["a"].mappable is grid["a"].artist
    assert grid.colorbars["v1"].norm is grid["v1"].artist.norm
    assert images["v1"].data[0, 0] == 2000
    common = draw({"a": images["a"], "b": images["b"]}, shared=True)
    assert common["a"].artist.get_clim() == (2, 12)
    # A second draw must not apply the epoch conversion a second time.
    again = draw({"b": common["b"].image}, unit="kpc")
    np.testing.assert_allclose(again["b"].image.data, [[6.0]])


@pytest.mark.parametrize(
    "options",
    [
        {"scale_groups": [("a", "b"), ("b", "c")]},
        {"scale_groups": [("a", "a")]},
        {"scale_groups": [("a", "unknown")]},
        {"scale_groups": [("a", "c")]},
        {"scale_groups": [("a", "b")], "shared": True},
        {"scale_groups": [("a", "b")], "styles": {"a": "magma", "b": "viridis"}},
        {"scale_groups": [("a", "b")], "units": {"a": "kpc", "b": "pc"}},
    ],
)
def test_reject_scale_conflicts_before_drawing(options):
    from pynbodyext.plot.panels import draw

    a, c = ImageData([[1.0]], units="kpc"), ImageData([[1.0]], units="K")
    fig, axes = plt.subplots(1, 3)
    with pytest.raises(ValueError):
        draw({"a": a, "b": a, "c": c}, axes=dict(zip("abc", axes, strict=True)), **options)
    assert len(fig.axes) == 3 and not any(ax.has_data() for ax in axes)


def test_repeated_field_existing_axes_and_layers():
    from pynbodyext.plot.panels import draw

    img = ImageData(np.arange(6).reshape(2, 3))
    fig, (left, right) = plt.subplots(1, 2)
    left.set(xlim=(2.5, 0.5), ylim=(0.5, 1.5), xlabel="u", ylabel="v", title="My title")
    grid = draw(
        {"m": img},
        fields={"left": "m", "right": "m"},
        styles={"left": "magma"},
        axes={"left": left, "right": right},
        colorbar=False,
    )
    assert grid["left"].image is grid["right"].image is img
    assert not grid.colorbars
    assert left.get_xlim() == (2.5, 0.5) and left.get_ylim() == (0.5, 1.5)
    assert (left.get_xlabel(), left.get_ylabel(), left.get_title()) == ("u", "v", "My title")
    grid["right"].labels(x="X", y="Y", title="m")
    grid["right"].ticks(direction="in", top=True)
    assert right.get_xlabel() == "X" and right.get_ylabel() == "Y"
    assert right.get_xlim() == (0, 3) and right.get_ylim() == (0, 2)
    box = grid["left"].box((0.5, 2, 0.5, 1), edgecolor="red")
    assert box.get_bbox().bounds == (0.5, 0.5, 1.5, 0.5)
    assert grid["left"].text("Z", coords="figure").get_transform() is fig.transFigure
    assert grid["left"].text("Z", coords="data").get_transform() is left.transData
    assert grid["left"].text("Z", coords="pixel", at=(2, 1)).get_position() == (2.5, 1.5)
    fig.canvas.draw()


def test_inset_reuses_uneven_grid_on_existing_axes():
    from pynbodyext.plot.panels import draw

    img = ImageData(np.arange(6.0).reshape(2, 3), x_edges=[0, 1, 2, 4], y_edges=[0, 1, 2], x_units="kpc", y_units="kpc")
    fig, (left, right) = plt.subplots(1, 2)
    left.set_xlim(4, 0)
    panel = draw({"m": img}, axes={"m": left}, colorbar=False)["m"]
    child = panel.inset((1, 3, 0, 1), ax=right, indicator=True)
    assert child.ax is right and isinstance(child.artist, QuadMesh)
    assert child.image is panel.image and child.artist.norm is panel.artist.norm
    assert right.get_xlim() == (3, 1) and right.get_ylim() == (0, 1)
    assert child.indicator.rectangle.get_bbox().bounds == (1, 0, 2, 1)
    with pytest.raises(ValueError, match="width"):
        child.scalebar("3 kpc")
    child.scalebar("1 kpc")
    assert left.get_xlim() == (4, 0)
    fig.canvas.draw()
    with pytest.raises(ValueError):
        panel.inset((1, 3, 0, 1), ax=right, bounds=(0, 0, 0.3, 0.3))
    for roi in [(3, 1, 0, 1), (1, np.nan, 0, 1), (-1, 2, 0, 1)]:
        with pytest.raises(ValueError):
            panel.inset(roi, bounds=(0, 0, 0.3, 0.3))
    assert not left.child_axes


def test_unit_bearing_detector_bounds_and_partially_visible_width():
    from pynbodyext.plot.panels import draw

    img = ImageData([[1.0, 2.0]], extent=(0, 2, 0, 1), x_units="kpc", y_units="kpc")
    panel = draw({"m": img})["m"]
    roi = SimArray((100.0, 500.0, 200.0, 600.0), "pc")
    np.testing.assert_allclose(panel.box(roi).get_bbox().bounds, (0.1, 0.2, 0.4, 0.4))
    zoom = panel.inset(roi, bounds=(0.5, 0.5, 0.3, 0.3))
    np.testing.assert_allclose(zoom.ax.get_xlim(), [0.1, 0.5])
    panel.ax.set_xlim(-1, 0.5)
    with pytest.raises(ValueError, match="width"):
        panel.scalebar("1 kpc")


def test_drawing_one_image_with_a_custom_unit_label_needs_no_conversion():
    from pynbodyext.plot.panels import draw

    img = ImageData([[1.0, 2.0]], units="arbitrary units")
    grid = draw({"m": img})
    assert grid["m"].image is img
    assert grid.colorbars["m"].ax.get_ylabel() == "arbitrary units"
