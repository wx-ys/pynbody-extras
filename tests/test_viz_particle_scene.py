"""Particle colours are assigned before projection. Stretch only the complete sum."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz


def camera():
    return viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 2, (4, 2))


def gas():
    return {
        "pos": SimArray([[500, 500, 0], [500, 500, 0]], "pc"),
        "mass": SimArray([1.0, 2.0], "2 Msol"),
        "temp": SimArray([1.0, 100.0], "K"),
    }


def test_colour_before_projection_and_expose_once():
    p = viz.particles(gas(), color="temp", scale="log", limits=(1, 100), cmap=[[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    expected = np.zeros((2, 4, 3))
    expected[1, 2] = [4, 0, 2]
    np.testing.assert_allclose(p.linear(camera()), expected)
    stars = {"pos": [[0.5, 0.5, 0]], "rgb": [[1, 0.5, 0]], "fade": [0.25]}
    both = p.add(stars, color="rgb", intensity=None, weight="fade", brightness=4)
    expected[1, 2] += [1, 0.5, 0]
    np.testing.assert_allclose(both.linear(camera()), expected)
    image = both.image(camera(), exposure=0.25)
    assert isinstance(image, viz.RGBImage) and image.extent == (-2, 2, -1, 1)
    np.testing.assert_allclose(image.data, -np.expm1(-expected * 0.25))
    np.testing.assert_array_equal(p.linear(camera())[1, 2], [4, 0, 2])


def test_minimum_radius_changes_only_display_and_tracks_pixel_size():
    s = pynbody.new(gas=1)
    s["pos"] = SimArray([[0.0, 0.0, 0.0]], "kpc")
    s["mass"] = SimArray([2.0], "Msol")
    s["smooth"] = SimArray([50.0], "pc")
    p = viz.particles(s, smooth="smooth", color=(1.0, 0.0, 0.25))
    for nx in (4, 8):
        cam = viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 2, (nx, nx // 2))
        assert p.linear(cam).sum() == 0
        ref = viz.particle_preview(cam, s["pos"], s["mass"], smooth=np.hypot(0.05, 4 / nx))
        assert ref.sum() > 0
        np.testing.assert_allclose(p.linear(cam, min_radius_px=1), ref[..., None] * [1, 0, 0.25])
    np.testing.assert_allclose(s["smooth"].in_units("pc"), [50])
    assert p.linear(camera()).sum() == 0


def test_fixed_colour_unit_conversion_and_finite_range():
    data = gas()
    data["temp"] = SimArray([0.001, 0.1], "1000 K")
    p = viz.particles(data, color="temp", color_unit="K", limits=(1, 100), cmap="inferno")
    from pynbodyext.plot.image import get_cmap

    expected = np.array([2, 4]) @ get_cmap("inferno")([0.0, 1.0])[:, :3]
    np.testing.assert_allclose(p.linear(camera())[1, 2], expected)
    empty = {"pos": np.empty((0, 3)), "mass": [], "temp": []}
    np.testing.assert_array_equal(viz.particles(empty, color="temp").preview(camera()), 0)


@pytest.mark.parametrize(
    "setting",
    [
        {"limits": (2, 1), "color": "temp"},
        {"color": "temp", "scale": "log", "limits": (0, 1)},
        {"scale": "unknown"},
        {"brightness": -1},
        {"color": [1, 0, 3]},
        {"smooth": 0},
        {"color": "temp", "cmap": np.ones((1, 3))},
        {"smooth": [1, 2, 3]},
    ],
)
def test_invalid_display_settings(setting):
    with pytest.raises(ValueError):
        viz.particles(gas(), **setting).preview(camera())


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        viz.particles(dict(gas(), mass=[1, -1])).preview(camera())
    with pytest.raises(ValueError):
        viz.particles(gas()).preview(camera(), min_radius_px=np.nan)
    with pytest.raises(ValueError):
        viz.particles(gas()).preview(camera(), exposure=-1)
    with pytest.raises(ValueError):
        viz.particles(gas()).preview(viz.Camera.panorama([0, 0, 0], [0, 0, 1], 4, (4, 2)))
