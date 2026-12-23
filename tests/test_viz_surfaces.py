"""Threshold surfaces report cell entries from the requested near plane."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.properties import LeafGrid


def slab(periodic=False):
    return viz.grid(
        {
            "speed": np.array([[[1, np.nan]], [[2, np.inf]], [[9, 1]]]),
            "temp": np.array([[[10, 20]], [[30, 40]], [[50, 60]]], dtype=float),
        },
        axes=("z", "y", "x"),
        edges=([0, 1, 3, 4], [-0.5, 0.5], [-1, 0, 1]),
        units={"speed": "km s^-1", "temp": "K"},
        periodic=periodic,
    )


def camera(normal=(0, 0, 1)):
    return viz.Camera((0, 0, 2), normal, (4, 1), 8, (4, 1))


@pytest.mark.parametrize("batch_size", [1, 3, 4096])
def test_first_reached_cell_at_physical_entry(batch_size):
    gas = slab()
    cam = camera()
    hit = viz.first_surface(
        viz.scene(gas), cam, field="speed", threshold="2000 m s^-1", color_by="temp", batch_size=batch_size
    )
    assert isinstance(hit, viz.Surface)
    assert hit.depth.units.ratio("kpc") == pytest.approx(1)
    assert hit.values.units.ratio("K") == pytest.approx(1)
    np.testing.assert_array_equal(hit.depth.x_edges, cam.edges[0])
    np.testing.assert_allclose(hit.depth.data, [[np.nan, 3, np.nan, np.nan]])
    np.testing.assert_allclose(hit.values.data, [[np.nan, 30, np.nan, np.nan]])
    rgb = hit.rgb(cmap="gray", limits=(0, 60), ambient=1)
    np.testing.assert_allclose(rgb[0, 1], 0.5, atol=0.003)
    np.testing.assert_array_equal(rgb[0, [0, 2, 3]], 0)
    other = viz.first_surface(gas, camera((0, 0, -1)), field="speed", threshold=2, color_by="speed")
    np.testing.assert_allclose(other.depth.data, [[np.nan, np.nan, 2, np.nan]])
    np.testing.assert_allclose(other.values.data, [[np.nan, np.nan, 9, np.nan]])


def test_periodic_start_inside_and_missing_color_preserve_depth():
    gas = slab(periodic=True)
    gas["temp"][1, 0, 0] = np.nan
    hit = viz.first_surface(gas, camera(), field="speed", threshold=2, color_by="temp")
    np.testing.assert_allclose(hit.depth.data, [[np.nan, 0, np.nan, 0]])
    assert np.isnan(hit.values.data).all()
    np.testing.assert_array_equal(hit.rgb(), 0)
    mono = viz.first_surface(gas, camera(), field="speed", threshold=2)
    assert mono.values is None
    np.testing.assert_array_equal(mono.rgb(color=(1, 0, 0), ambient=1)[0, 1], [1, 0, 0])
    empty = viz.first_surface(gas, camera(), field="speed", threshold=10, color_by="temp")
    assert np.isnan(empty.depth.data).all()
    np.testing.assert_array_equal(empty.rgb(scale="log"), 0)


def test_surface_focus_agrees_with_full_detector_without_rounding_threshold_down():
    gas = slab()
    gas["speed"] = gas["speed"].astype(np.float32)
    cam = camera()
    limit = np.nextafter(2.0, np.inf)
    hit = viz.first_surface(gas, cam, field="speed", threshold=limit)
    viewer = viz.explore(gas, viz.view(cam).maximum("speed"), focus_field="speed", preview_size=1)
    target = viewer.focus((1, 0), method="first_surface", threshold=limit)
    assert hit.depth.data[0, 1] == pytest.approx(5)
    start, _ = cam.rays(1, 2)
    np.testing.assert_allclose(target, start[0] + hit.depth.data[0, 1] * cam.normal)


def test_voronoi_single_walk_and_no_gradient_approximation(monkeypatch):
    gas = viz.VoronoiVolume([[0, 0, 0], [0, 0, 2], [0, 0, 4]], rho=[1, 2, 5], T=[10, 20, 30])
    trace = gas._trace
    calls = []

    def count(start, end):
        calls.append(len(start))
        return trace(start, end)

    monkeypatch.setattr(gas, "_trace", count)
    hit = viz.first_surface(gas, camera(), threshold=2, color_by="T", batch_size=3)
    assert calls == [3, 1]
    np.testing.assert_allclose(hit.depth.data, 3)
    np.testing.assert_allclose(hit.values.data, 20)
    for field in ("T", "rho"):
        reconstructed = gas.with_gradients(gradients={field: np.ones((3, 3))}, limit=False)
        with pytest.raises(ValueError, match="gradient|reconstruct"):
            viz.first_surface(reconstructed, camera(), threshold=2, color_by="T")


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_leaf_bounds_and_periodic_entry(periodic, fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr("pynbodyext.viz.leaves._native_leaf", lambda: None)
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[0.2, 0.2, 0.2]], "kpc")
    sim["mass"] = SimArray([1], "Msol")
    tree = LeafGrid([0, 0, 0], [2, 2, 2], min_depth=1, max_depth=1, periodic=periodic)(sim)
    tree["rho"] = SimArray(np.ones(len(tree["volume"])), "Msol kpc^-3")
    cam = viz.Camera((1, 1, 1), (1, 0, 0), 1, 4, (2, 3))
    hit = viz.first_surface(tree, cam, threshold=SimArray(0.1, "Msol kpc^-3"), color_by="rho", batch_size=2)
    np.testing.assert_allclose(hit.depth.data, 0 if periodic else 1)
    np.testing.assert_allclose(hit.values.data, 1)


@pytest.mark.parametrize("fallback", [False, True])
def test_fisheye_uses_distance_from_near_endpoint_and_aperture(fallback, monkeypatch):
    if fallback:
        monkeypatch.setattr("pynbodyext.imaging.volume.transfer._volume_kernel", lambda name: None)
    gas = slab()
    cam = viz.Camera.fisheye((0, 0, -1), (0, 0, 1), 7, (11, 9), near=0.25, fov=100)
    hit = viz.first_surface(gas, cam, field="speed", threshold=1, batch_size=5)
    expected = np.full((9, 11), np.nan)
    for x, y in np.argwhere(cam.valid_pixels):
        profile = viz.ray_profile(gas, cam, pixel=(x, y), fields=["speed"])
        eligible = np.flatnonzero(np.isfinite(profile.samples["speed"]) & (profile.samples["speed"] >= 1))
        if eligible.size:
            i = eligible[0]
            expected[y, x] = profile.depth[i] - 0.5 * profile.length[i]
    assert np.isfinite(expected).any()
    np.testing.assert_allclose(hit.depth.data, expected, atol=1e-14)
    with pytest.raises(ValueError, match="orthographic"):
        hit.rgb()


@pytest.mark.parametrize("bad", [np.nan, np.inf, True, [1], "1 K", np.ma.array(1, mask=True)])
def test_invalid_thresholds(bad):
    with pytest.raises(ValueError, match="threshold|unit"):
        viz.first_surface(slab(), camera(), field="speed", threshold=bad)
