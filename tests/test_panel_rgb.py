"""Pre-coloured pixels sharing a page with measured scalar images."""

import subprocess
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pynbodyext import viz
from pynbodyext.plot import panels


@pytest.fixture(autouse=True)
def close_figures():
    before = set(plt.get_fignums())
    yield
    for number in set(plt.get_fignums()) - before:
        plt.close(number)


def test_rgb_construction_keeps_plotting_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import numpy as np
from pynbodyext import viz
rgb = viz.RGBImage(np.zeros((3, 4, 3)))
assert not {"matplotlib", "pynbodyext.plot"} & sys.modules.keys()
assert rgb.shape == (3, 4)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "dtype,channels", [(np.uint8, 3), (np.uint8, 4), (np.float16, 3), (np.float32, 3), (np.float64, 4)]
)
def test_precoloured_native_display_and_inset(dtype, channels):
    data = np.zeros((3, 5, channels), dtype=dtype)
    data[0, 0, 0] = 255 if dtype == np.uint8 else 1
    data[-1, -1, 1] = data[0, 0, 0]
    if channels == 4:
        data[..., 3] = data[0, 0, 0]
    data.setflags(write=False)
    image = viz.RGBImage(data, extent=(-5, 5, -3, 3), x_units="kpc", y_units="kpc", x_label="sky x", y_label="sky y")
    assert isinstance(image, panels.RGBImage)
    assert image.shape == (3, 5)
    assert image.pixel_size == (2, 2)
    fig, ax = plt.subplots()
    ax.set(xlim=(4, -4), ylabel="native", title="sky")
    grid = panels.draw({"light": image}, axes={"light": ax}, shared=True)
    panel = grid["light"]
    assert panel.image is image and not grid.colorbars
    assert "sky x" in ax.get_xlabel() and "kpc" in ax.get_xlabel()
    assert ax.get_xlim() == (4, -4) and ax.get_ylabel() == "native" and ax.get_title() == "sky"
    assert panel.text("1", at=(0, 0), coords="pixel").get_position() == (-4, -2)
    assert panel.aperture("500 pc").radius == pytest.approx(0.5)
    assert panel.scalebar("2 kpc").axes is ax
    child = panel.inset((-3, 1, -1, 3), bounds=(0.2, 0.3, 0.4, 0.4), indicator=True)
    assert child.ax.get_xlim() == (1, -3) and child.indicator is not None
    for p in (panel, child):
        np.testing.assert_array_equal(p.artist.get_array(), data)
        np.testing.assert_allclose(p.artist.get_extent(), image.extent)
        assert p.artist.origin == "lower"
    with pytest.raises(ValueError):
        panel.colorbar(bounds=(0.1, 0.2, 0.8, 0.04))
    with pytest.raises(ValueError):
        panels.colorbar(panel.artist, bounds=(0.1, 0.2, 0.8, 0.04))
    assert len(ax.child_axes) == 1
    fig.canvas.draw()


def test_scalar_only_normalization_camera_and_registered_contours():
    bounds = {"extent": (-2, 2, -1, 1), "x_units": "kpc", "y_units": "kpc"}
    rgb = viz.RGBImage(np.zeros((2, 4, 3)), **bounds)
    temp = viz.ImageData(np.arange(8.0).reshape(2, 4) + 1, units="K", **bounds)
    cam = viz.Camera((0, 0, 0), (0, 0, 1), (4, 2), 2, (4, 2))
    grid = viz.panels(
        {"light": rgb, "T": temp},
        fields={"L": "light", "a": "T", "b": "T"},
        mosaic="Lab;ccc",
        camera=cam,
        shared=True,
        style={"norm": "log"},
        cbar_axes={"a": "c"},
        gridspec_kw={"height_ratios": [1, 0.08]},
    )
    assert set(grid.colorbars) == {"a", "b"} and grid.colorbars["a"] is grid.colorbars["b"]
    assert grid.colorbars["a"].mappable is grid["a"].artist
    assert grid["a"].artist.get_clim() == (1, 8)
    assert grid["L"].camera is cam
    np.testing.assert_allclose(grid["L"].particles([[0, 0, 0]]).get_offsets(), [[0, 0]])
    grid["L"].contour("T", levels=[3.0])
    with pytest.raises(TypeError):
        grid["a"].contour("light")
    with pytest.raises(ValueError):
        viz.panels({"sky": viz.RGBImage(rgb.data)}, camera=cam)
    grid.figure.canvas.draw()


def test_pixel_centres_and_rgb_rendered_channels():
    data = np.zeros((2, 3, 3), dtype=np.uint8)
    data[0, 0] = [19, 38, 241]
    data[1, 2] = [225, 118, 5]
    grid = viz.panels({"light": viz.RGBImage(data)})
    grid.figure.canvas.draw()
    p = grid["light"]
    np.testing.assert_array_equal(p.artist.get_extent(), [0, 3, 0, 2])
    buf = np.asarray(grid.figure.canvas.buffer_rgba())
    for y, x in ((0, 0), (1, 2)):
        i, j = p.ax.transData.transform((x + 0.5, y + 0.5)).astype(int)
        np.testing.assert_array_equal(buf[-1 - j, i, :3], data[y, x])


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 3)),
        np.ones((3, 4, 2)),
        np.ones((0, 1, 3)),
        np.ones((3, 4, 5)),
        np.full((1, 2, 4), -0.1),
        np.full((2, 3, 3), 1.1),
        np.full((2, 3, 3), np.nan),
        np.ones((2, 2, 3), dtype=np.uint16),
        np.ma.masked_all((1, 1, 3)),
    ],
)
def test_rgb_rejects_invalid_channels(bad):
    with pytest.raises((TypeError, ValueError)):
        viz.RGBImage(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"styles": {"rgb": "magma"}},
        {"units": {"rgb": "K"}},
        {"scale_groups": [("a", "rgb")]},
        {"cbar_axes": {"rgb": "cb"}},
    ],
)
def test_no_scalar_settings_on_rgb_ids(options):
    fig, (left, right) = plt.subplots(1, 2)
    images = {"a": viz.ImageData(np.ones((3, 4))), "rgb": viz.RGBImage(np.zeros((3, 4, 3)))}
    with pytest.raises(ValueError):
        viz.panels(images, axes={"a": left, "rgb": right}, **options)
    assert not any(ax.has_data() for ax in fig.axes)


def test_uniform_grid_and_scalar_partition():
    pixels = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="uniform"):
        viz.RGBImage(pixels, x_edges=[0, 1, 3], y_edges=[0, 1, 2])
    with pytest.raises(ValueError):
        viz.RGBImage(pixels, extent=(0, 2, 0, 0))
    images = {"a": viz.ImageData(np.ones((2, 2))), "b": viz.RGBImage(pixels)}
    for partition in (viz.partition, panels.partition):
        with pytest.raises(TypeError, match="scalar"):
            partition(images, regions=["ab"])


def test_six_panel_example(tmp_path):
    from examples import zoom_panels as demo

    snapshot = demo.synthetic(32)
    bundle = tmp_path / "example.npz"
    demo.save(bundle, snapshot)
    fig, grid = demo.plot(demo.read(bundle))
    fig.canvas.draw()
    assert set(grid.axes) == {"box", "slab", "zoom", "halo", "group", "galaxy"}
    assert len(fig.axes) == 6 and not grid.colorbars
    assert len(fig.artists) == 4
    for key in ("group", "galaxy"):
        assert isinstance(grid[key].image, viz.RGBImage)
        np.testing.assert_array_equal(grid[key].artist.get_array(), snapshot[key])
    for ax in grid.axes.values():
        assert ax.bbox.width == pytest.approx(ax.bbox.height)
