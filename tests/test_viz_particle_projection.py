"""Compare indexed, fused and approximate colour previews with direct scalar projections."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.viz import _gpu, _preview_sph


def _project(camera, xyz, rgb, h, *, backend="numpy", multiresolution=False):
    from pynbodyext.viz._particle_projection import project_rgb

    return project_rgb(camera, xyz, rgb, h, backend=backend, multiresolution=multiresolution)


def _scalar(camera, xyz, rgb, h):
    return np.stack([viz.particle_preview(camera, xyz, field, smooth=h) for field in rgb.T], axis=-1)


def _camera():
    return viz.Camera((1e5, -2e5, 3e5), (1, -2, 3), (8, 5), 4, (53, 32))


@pytest.mark.parametrize("period", [None, [9.0, 11.0, 13.0]])
def test_camera_rows_match_direct_rotated_projection_and_nearest_images(period):
    cam = _camera()
    rng = np.random.default_rng(42)
    xyz = cam.center + rng.uniform(-12, 12, size=(1709, 3))
    reach = rng.uniform(0, 2, len(xyz))
    reach[::3] = 0.0
    reach[0] = 500
    index = viz.SpatialIndex(xyz, boxsize=period, support=SimArray(reach * 1000, "pc"), cells=9)
    delta = xyz - cam.center
    if period is not None:
        delta -= np.floor(delta / period + 0.5) * period
    x, y, z = delta @ cam.horizontal, delta @ cam.vertical, delta @ cam.normal
    distance = np.hypot(np.maximum(np.abs(x) - 4, 0), np.maximum(np.abs(y) - 2.5, 0))
    expected = np.flatnonzero((z >= -2) & (z < 2) & (distance <= reach))
    rows = index.camera(cam)
    np.testing.assert_array_equal(np.sort(rows), expected)
    np.testing.assert_array_equal(index.camera(cam, fraction=0.25), rows[: (len(rows) + 3) // 4])
    assert not index.camera(cam, fraction=0.0).size
    with pytest.raises(ValueError, match="fraction"):
        index.camera(cam, fraction=1.01)


def test_indexed_view_respects_point_edges_depth_support_and_original_rows():
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 6, (8, 4))
    xyz = np.array(
        [
            [-2, -1, -3],
            [2, 0, 0],
            [0, 1, 0],
            [0, 0, 3],
            [2.25, 0, 0],
            [2.25, 1.25, 0],
            [2.25, 1.25, 0],
            [0, 0, -3.1],
            [0, 0, 0],
            [0, 0, 0],
        ]
    )
    support = np.array([0, 0, 0, 8, 0.75, 0.3, 0.8, 8, 0, 0])
    index = viz.SpatialIndex(xyz, support=support, cells=12)
    rows = index.camera(cam)
    np.testing.assert_array_equal(np.sort(rows), [0, 4, 6, 8, 9])
    assert not viz.SpatialIndex(np.empty((0, 3))).camera(cam).size
    # Half-period ties belong to the negative side and each row appears once.
    periodic = viz.SpatialIndex([[6, 0, 0], [-6, 0, 0], [3.9, 0, 0]], boxsize=4)
    np.testing.assert_array_equal(np.sort(periodic.camera(cam)), [0, 1, 2])
    with pytest.raises(ValueError, match="orthographic"):
        index.camera(viz.Camera.panorama(cam.center, cam.normal, 4, (12, 6)))


@pytest.mark.parametrize("smooth", [False, True])
def test_fused_preview_handles_strides_empty_input_and_small_batches(smooth, monkeypatch):
    rng = np.random.default_rng(21)
    cam = _camera()
    xyz = cam.center + rng.normal(0, 2, size=(137, 3))
    rgb = rng.random((137, 6))[:, ::2]
    rgb[::2, 0] = 0
    rgb[0] = 0
    h = rng.uniform(0.04, 0.5, len(xyz)) if smooth else None
    expected = _scalar(cam, xyz, rgb, h)
    monkeypatch.setattr(_preview_sph, "_PAIR_BUDGET", 126)
    result = _project(cam, xyz, rgb, h)
    assert result.dtype == np.float64 and result.shape == (32, 53, 3)
    np.testing.assert_allclose(result, expected, rtol=3e-14)
    empty = _project(cam, xyz[:0], rgb[:0], None if h is None else h[:0])
    np.testing.assert_array_equal(empty, np.zeros_like(result))


def test_cull_outside_kernels_before_one_shared_scatter(monkeypatch):
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (4, 2), 2, (23, 11))
    xyz = np.array([[0.0, 0, 0], [2.2, 0, 0], [2.4, 1.4, 0], [0, 0, 1], [8, 8, 0]])
    rgb = np.arange(1, 16, dtype=float).reshape(-1, 3)
    h = np.full(5, 0.25)
    expected = _scalar(cam, xyz, rgb, h)
    assert np.all(expected[:, -1].max(axis=0) > 0)
    calls = []
    scatter = _preview_sph.scatter_pairs

    def count(points, *args):
        calls.append(len(points))
        return scatter(points, *args)

    monkeypatch.setattr(_preview_sph, "scatter_pairs", count)
    np.testing.assert_allclose(_project(cam, xyz, rgb, h), expected, rtol=1e-14)
    assert calls == [2]


def test_multiple_coarse_levels_interpolate_in_physical_coordinates_with_guards():
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (65 / 16, 39 / 16), 4, (65, 39))
    xyz = np.array([[0, 0, 0], [2.07, 1.25, 0], [-2.1, -1.2, 0]])
    h = np.array([1.3, 9, 19]) / 16
    rgb = np.eye(3)
    actual = _project(cam, xyz, rgb, h, multiresolution=True)
    reference = _scalar(cam, xyz, rgb, h)
    np.testing.assert_array_equal(actual[..., 0], reference[..., 0])
    for channel, factor in ((1, 2), (2, 4)):
        shape = np.ceil(np.array(cam.resolution) / factor).astype(int) + 2
        padded = viz.Camera(cam.center, cam.normal, shape * factor / 16, cam.depth, shape)
        coarse = viz.particle_preview(padded, xyz[[channel]], [1], smooth=h[channel])
        x, y = [(np.arange(n) + 0.5 - n / 2) / 16 for n in cam.resolution]
        u, v = [(np.arange(n) + 0.5 - n / 2) * factor / 16 for n in shape]
        horizontal = np.array([np.interp(x, u, row) for row in coarse])
        expected = np.array([np.interp(y, v, col) for col in horizontal.T]).T
        np.testing.assert_allclose(actual[..., channel], expected, atol=1e-14)
    assert actual[-1, -1, 1] > 0 and actual[0, 0, 2] > 0
    assert np.sum(np.abs(actual - reference)) < 0.03 * reference.sum()


@pytest.mark.parametrize("h", [None, np.array([0.4])])
def test_device_failure_restarts_in_numpy(monkeypatch, h):
    cam = _camera()
    xyz, rgb = cam.center[None, :], np.array([[0, 1.0, 0.4]])

    def unavailable(*args):
        raise RuntimeError("device unavailable")

    monkeypatch.setattr(_gpu, "compute", unavailable)
    with pytest.raises(RuntimeError, match="device unavailable"):
        _project(cam, xyz, rgb, h, backend="gpu")
    with pytest.warns(RuntimeWarning, match="device unavailable"):
        recovered = _project(cam, xyz, rgb, h, backend="auto")
    np.testing.assert_array_equal(recovered, _project(cam, xyz, rgb, h))


@pytest.fixture(scope="module")
def device():
    pytest.importorskip("wgpu")
    from wgpu.utils import get_default_device

    try:
        return get_default_device()
    except RuntimeError as exc:
        pytest.skip(f"No WebGPU adapter: {exc}")


@pytest.mark.parametrize("smooth,coarse", [(False, False), (True, False), (True, True)])
def test_real_device_matches_numpy_for_independent_channels(device, smooth, coarse):
    rng = np.random.default_rng(444)
    cam = _camera()
    xyz = cam.center + rng.normal(size=(101, 3))
    rgb = rng.random(xyz.shape)
    rgb[:70, 0] = 0
    rgb[31:, 2] = 0
    h = np.geomspace(0.06, 2.7, len(xyz)) if smooth else None
    wanted = _project(cam, xyz, rgb, h, multiresolution=coarse)
    actual = _project(cam, xyz, rgb, h, backend="gpu", multiresolution=coarse)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, wanted, rtol=2e-6, atol=2e-5 * wanted.max())
    assert np.abs(actual - wanted).sum() < 5e-5 * wanted.sum()


def test_device_preserves_narrow_rgb_and_rejects_underflow(device):
    cam = viz.Camera([0, 0, 0], [0, 0, 1], (8, 6), 1, (33, 31))
    xyz = np.array([[4e-9, 0, 0]])
    rgb = np.array([[0.0, 1e-3, 1e-4]])
    h = np.array([1e-8])
    expected = _project(cam, xyz, rgb, h)
    assert expected[15, 16, 1] > 0
    np.testing.assert_allclose(_project(cam, xyz, rgb, h, backend="gpu"), expected, rtol=2e-6)
    with pytest.raises(RuntimeError, match="too small for WebGPU"):
        _project(cam, xyz, rgb * 1e-100, h, backend="gpu")
