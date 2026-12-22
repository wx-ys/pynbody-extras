"""World coordinates, observer distances and pixel ordering for volume cameras."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.properties.winds import _unit_vector
from pynbodyext.util.camera import Camera, _sky


def test_orthographic_rectangular_pixel_centers_and_batches():
    center = SimArray([1000.0, 2000, 3000], "pc")
    camera = Camera(center, [0, 0, 1e250], SimArray([4000, 3000], "pc"), "6 kpc", (2, 3))
    center[:] = 0
    assert camera.projection == "orthographic"
    assert camera.resolution == (2, 3)
    assert camera.axes == ("horizontal", "vertical")
    near, far = camera.rays()
    expected = np.array([[x, y, 0] for x in (0, 2) for y in (1, 2, 3)])
    np.testing.assert_allclose(near, expected, atol=1e-14)
    np.testing.assert_allclose(far, expected + [0, 0, 6])
    np.testing.assert_array_equal(camera.rays(2, 5)[0], near[2:5])
    np.testing.assert_array_equal(camera.rays(3)[1], far[3:])
    assert camera.rays(4, 4)[0].shape == (0, 3)
    meta = camera.metadata()
    np.testing.assert_allclose(meta["edges"][0].in_units("pc"), [-2000, 0, 2000])
    assert meta["depth"].in_units("pc") == pytest.approx(6000)
    for array in (camera.center, camera.normal, *camera.edges):
        assert not array.flags.writeable
    with pytest.raises(FrozenInstanceError):
        camera.depth = 9


def test_perspective_offsets_are_radial_and_share_lightcone_geometry():
    observer = [3, 2, 1]
    normal = [1, 0, 0]
    north = [0, 0, 2]
    camera = Camera.perspective(observer, normal, ("90 deg", 60), 4, (3, 5), north=north, near="500 pc")
    assert camera.projection == "perspective"
    near, far = camera.rays()
    np.testing.assert_allclose(np.linalg.norm(near - observer, axis=1), 0.5)
    np.testing.assert_allclose(np.linalg.norm(far - observer, axis=1), 4.5)
    np.testing.assert_allclose(near[7], [3.5, 2, 1])
    np.testing.assert_allclose(far[7], [7.5, 2, 1])
    delta = far[0] - observer
    np.testing.assert_allclose(delta / delta[0], [1, -2 / 3, -0.8 / np.sqrt(3)])
    sky = _sky(normal, north, SimArray([90, 60], "deg"), (3, 5))
    np.testing.assert_allclose((far - near).reshape(3, 5, 3) / 4, sky["directions"], atol=1e-15)
    meta = camera.metadata()
    assert meta["edges"][0].units.is_dimensionless()
    np.testing.assert_allclose(meta["angular_edges"][0].in_units("deg")[[0, -1]], [-45, 45])
    np.testing.assert_allclose(meta["solid_angle"].in_units("sr").sum(), 4 * np.arcsin(np.sqrt(2) / 4))
    assert "directions" not in meta


def test_oblique_geometry_matches_existing_projection_arithmetic():
    center = SimArray([2100.0, -750, 100], "pc")
    camera = Camera(center, [1, 2, 3], (4, 2), 7, (5, 3))
    normal = _unit_vector([1, 2, 3])
    x = _unit_vector(np.cross(_unit_vector([0, 1, 0]), normal))
    y = np.cross(normal, x)
    a, b = np.linspace(-2, 2, 6), np.linspace(-1, 1, 4)
    i, j = np.divmod(np.arange(15), 3)
    pos = (
        np.asarray(center.in_units("kpc")) + x * ((a[i] + a[i + 1]) / 2)[:, None] + y * ((b[j] + b[j + 1]) / 2)[:, None]
    )
    near, far = camera.rays()
    np.testing.assert_array_equal(near, pos - 7 * normal / 2)
    np.testing.assert_array_equal(far, pos + 7 * normal / 2)


def test_unresolvable_pixel_edges_and_radial_interval():
    with pytest.raises(ValueError):
        Camera([0] * 3, [0, 0, 1], np.nextafter(0.0, 1.0), 2, 2)
    with pytest.raises(ValueError):
        Camera.perspective([0] * 3, [0, 0, 1], 90, 1e308, 2, near=1e308)


def test_component_units_for_camera_position_and_width():
    center = [SimArray(1000.0, "pc"), "2 kpc", 3]
    width = (SimArray(1.0, "pc"), SimArray(2.0, "pc"))
    camera = Camera(center, [0, 0, 1], width, 1, 1)
    np.testing.assert_allclose(camera.center, [1, 2, 3])
    np.testing.assert_allclose(camera.edges[0].in_units("pc"), [-0.5, 0.5])
    np.testing.assert_allclose(camera.edges[1].in_units("pc"), [-1, 1])
    perspective = Camera.perspective(center, [0, 0, 1], (30, "45 deg"), 1, 1)
    np.testing.assert_allclose(perspective.rays()[0], [[1, 2, 3]])


@pytest.mark.parametrize("name", ["center", "normal", "width", "depth", "resolution"])
def test_reject_masked_parameters(name):
    params = {"center": [0] * 3, "normal": [0, 0, 1], "width": 1, "depth": 1, "resolution": 2}
    params[name] = np.ma.array(params[name], mask=True)
    with pytest.raises(ValueError, match="mask"):
        Camera(**params)


def test_masked_near_and_components():
    masked = np.ma.array(1, mask=True)
    with pytest.raises(ValueError, match="mask"):
        Camera.perspective([0] * 3, [0, 0, 1], 30, 1, 1, near=masked)
    with pytest.raises(ValueError, match="mask"):
        Camera([masked, 0, 0], [0, 0, 1], 2, 1, 1)


def test_unrepresentable_geometry_is_not_returned():
    with pytest.raises(ValueError):
        Camera([0, 0, 1e100], [0, 0, 1], 1, 1, 1).rays()
    with pytest.raises(ValueError):
        Camera.perspective([0, 0, 0], [1, 0, 0], 179.99999999999, 1, 128).metadata()


@pytest.mark.parametrize("interval", [(-1, 2), (2, 1), (True, 1), (0, 1.0), (2, 5)])
def test_invalid_ray_interval(interval):
    camera = Camera([0] * 3, [0, 1, 0], "1 kpc", 1, 2)
    with pytest.raises(ValueError):
        camera.rays(*interval)


@pytest.mark.parametrize(
    "update",
    [
        {"normal": [0] * 3},
        {"center": [1, 2, np.inf]},
        {"north": [0, 0, -1]},
        {"width": [-1, 2]},
        {"depth": np.nan},
        {"resolution": [1.5, 2]},
        {"resolution": 0},
    ],
)
def test_invalid_geometry(update):
    params = {"center": [0] * 3, "normal": [0, 0, 1], "width": 1, "depth": 1, "resolution": 2}
    with pytest.raises(ValueError):
        Camera(**(params | update))


def test_invalid_length_unit():
    with pytest.raises(units.UnitsException):
        Camera([0] * 3, [0, 0, 1], 1, "1 s", 2)


@pytest.mark.parametrize("fov,near", [(180, 0), (0, 0), ([20, 30, 40], 0), (30, -0.1)])
def test_invalid_perspective(fov, near):
    with pytest.raises(ValueError):
        Camera.perspective([0] * 3, [0, 0, 1], fov, 2, 1, near=near)
