"""LIC overlays use the same detector and component conventions as vector layers."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.image import AxesImage
from plot_helpers import close_figures as close_figures

from pynbodyext import viz
from pynbodyext.imaging.image import line_integral_convolution
from pynbodyext.plot.panels import draw, partition

pytestmark = pytest.mark.usefixtures("close_figures")


def test_lic_reuses_registered_pixels_and_keeps_colour_scale_and_viewport():
    y, x = np.indices((6, 8))
    base = viz.ImageData(x + y, extent=(-8, 8, -3, 3), x_units="kpc", y_units="kpc", units="K")
    u = viz.ImageData(x + 1, extent=(-8000, 8000, -3000, 3000), x_units="pc", y_units="pc", units="km s^-1")
    v = base.with_data(1000 * y, units="m s^-1")
    grid = draw({"T": base, "u": u, "v": v}, fields=["T"])
    panel = grid["T"]
    panel.ax.set(xlim=(6, -2), ylim=(-1, 1), aspect="auto")
    original = panel.artist
    mask = x > 0
    settings = dict(steps=3, step=0.75, kernel="box", seed=12, mask=mask)
    texture = panel.lic("u", "v", alpha=0.45, **settings)
    expected = line_integral_convolution(u, v, **settings)
    assert isinstance(texture, AxesImage)
    np.testing.assert_allclose(texture.get_array().filled(np.nan), expected.data)
    np.testing.assert_allclose(texture.get_clim(), np.nanpercentile(expected.data, (2, 98)))
    assert texture.get_alpha() == 0.45 and texture.get_cmap().name == "gray"
    assert texture.origin == "lower" and tuple(texture.get_extent()) == base.extent
    assert panel.artist is original is grid.colorbars["T"].mappable
    np.testing.assert_array_equal(original.get_array(), x + y)
    np.testing.assert_array_equal(base.data, x + y)
    grid.figure.canvas.draw()
    assert panel.ax.get_xlim() == (6, -2) and panel.ax.get_ylim() == (-1, 1)
    assert panel.ax.get_aspect() == "auto"


def test_lic_projects_xyz_on_rgb_without_tracing_again(monkeypatch):
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (8, 6), 2, (8, 6), north=[1, 0, 0])
    geometry = dict(extent=(-4, 4, -3, 3), x_units="kpc", y_units="kpc")
    rgb = viz.RGBImage(np.ones((6, 8, 3)), **geometry)
    panel = viz.panels({"light": rgb}, camera=cam)["light"]
    x = viz.ImageData(np.ones(rgb.shape), units="km s^-1", **geometry)
    y = x.with_data(x.data * 2000, units="m s^-1")
    z = x.with_data(x.data * 10)
    monkeypatch.setattr(viz.Camera, "rays", lambda *args, **kw: pytest.fail("Unexpected ray tracing"))
    texture = panel.lic(x, y, z)
    expected = line_integral_convolution(-2 * x.data, x.data)
    np.testing.assert_allclose(texture.get_array(), expected.data)
    np.testing.assert_array_equal(panel.artist.get_array(), rgb.data)
    assert texture.get_alpha() == 0.35


def test_lic_invalid_vectors_are_transparent_and_geometry_must_match():
    field = viz.ImageData(np.ones((4, 6)))
    zeros = field.with_data(np.zeros(field.shape))
    panel = draw({"mass": field})["mass"]
    texture = panel.lic(zeros, zeros)
    assert np.ma.getmaskarray(texture.get_array()).all()
    assert tuple(texture.get_extent()) == (0, 6, 0, 4)
    with pytest.raises(ValueError, match="camera"):
        panel.lic(field, field, field)
    with pytest.raises(ValueError, match="edge"):
        panel.lic(field, viz.ImageData(field.data, extent=(-3, 3, -2, 2)))
    with pytest.raises(ValueError, match="unit"):
        panel.lic(field.with_data(field.data, units="K"), field)
    uneven = viz.ImageData([[1, 2], [3, 4]], x_edges=[0, 1, 3], y_edges=[0, 1, 2])
    with pytest.raises(ValueError, match="uniform"):
        draw({"m": uneven})["m"].lic(uneven, uneven)


def test_lic_rejects_nonorthographic_camera():
    sky = viz.Camera.panorama([0, 0, 0], [0, 0, 1], 1, (8, 4))
    x, y = sky.edges
    field = viz.ImageData(np.ones((4, 8)), x_edges=x, y_edges=y)
    panel = viz.panels({"sky": field}, camera=sky)["sky"]
    with pytest.raises(ValueError, match="orthographic"):
        panel.lic(field, field)


def test_partition_lic_stays_on_the_selected_layer():
    field = viz.ImageData(np.ones((4, 6)))
    panel = partition({"a": field, "b": field}, regions=["ab"])["a"]
    texture = panel.lic("a", "b", alpha=0.5)
    np.testing.assert_allclose(texture.get_alpha(), panel.artist.get_alpha() * 0.5)
