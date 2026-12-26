"""A normalized statistic is independent of view composition and ray batching."""

import numpy as np
import pytest

from pynbodyext import viz
from pynbodyext.imaging.volume import transfer


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("mesh", [False, True])
@pytest.mark.parametrize("v,w", [(1e200, 1e120), (1e-200, 1e-130), (1e308, 1.0)])
def test_constant_field_mean_survives_extreme_products(monkeypatch, fallback, mesh, v, w):
    if fallback:
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    camera = viz.Camera((0, 0, 0), (0, 0, 1), 1, 2, 1)
    if mesh:
        gas = viz.VoronoiVolume([[0, 0, -0.5], [0, 0, 0.5]], v=[v, v], w=[w, w])
    else:
        gas = viz.grid({"v": np.full((1, 1, 2), v), "w": np.full((1, 1, 2), w)}, edges=([-1, 1], [-1, 1], [-1, 0, 1]))
    view = viz.view(camera).mean("v", weight="w")
    for request in (view, view.rms("v", weight="w")):
        np.testing.assert_allclose(request.apply(gas).image("v_mean").data, v, rtol=1e-14, atol=0)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_outlying_path_does_not_change_other_rays(batch_size):
    camera = viz.Camera((0, 0, 0), (0, 0, 1), (2, 1), 4, (2, 1))
    gas = viz.grid(
        {"v": np.array([[[0.0, 1e240]], [[1.0, 1.0]]]), "w": np.array([[[1e200, 1e-300]], [[1e308, 1.0]]])},
        edges=([-1, 0, 1], [-1, 1], [-2, 0, 2]),
    )
    obs = viz.view(camera).std("v", weight="w").apply(gas, batch_size=batch_size)
    np.testing.assert_allclose(obs.image("v_std").data, [[1e-10, 0.0]], rtol=1e-13, atol=0)


@pytest.mark.parametrize("largest, expected", [(1e308, 1e-64), (1e-300, 1e240 * 0.5)])
def test_rescaled_ray_preserves_dispersion_in_small_tail(largest, expected):
    camera = viz.Camera((0, 0, 0), (0, 0, 1), 1, 4, 1)
    gas = viz.grid(
        {"v": np.array([[[0.0, 1e240]]]), "w": np.array([[[largest, 1e-300]]])}, edges=([-1, 1], [-1, 1], [-2, 0, 2])
    )
    # For equal spans, sigma = abs(v2 - v1) * sqrt(w1*w2) / (w1+w2).
    obs = viz.view(camera).std("v", weight="w").apply(gas)
    np.testing.assert_allclose(obs.image("v_std").data, expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("depth", [3.0, 4.0, 7.0])
def test_equal_chords_preserve_the_smallest_positive_weight(depth):
    tiny = np.finfo(float).smallest_subnormal
    camera = viz.Camera((0, 0, 0), (0, 0, 1), 1, depth, 1)
    gas = viz.grid(
        {"v": np.array([[[0.0, 1e240]]]), "w": np.array([[[1e308, tiny]]])},
        edges=([-1, 1], [-1, 1], [-depth / 2, 0, depth / 2]),
    )
    obs = viz.view(camera).std("v", weight="w").apply(gas)
    expected = 1e240 * np.sqrt(tiny) / 1e154
    np.testing.assert_allclose(obs.image("v_std").data, expected, rtol=1e-8, atol=0)
