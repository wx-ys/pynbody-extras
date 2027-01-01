"""Signed projection agreement and collision-free catalogue exports."""

import math

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.photometry import fit
from pynbodyext.imaging.volume import transfer
from pynbodyext.kernels import grid_rays
from pynbodyext.properties import grid_ray, off_axis_projection


@pytest.mark.parametrize("values", [[1, 2, 3, 4], [1e16, 1, -1e16, 1], [1e16, 1, -1e16, 0]])
def test_signed_projection_retains_small_residuals(values, monkeypatch):
    data = SimArray(np.array(values, float).reshape(4, 1, 1), "K")
    grid = {"axes": ("x", "y", "z"), "edges": (np.arange(5), [0, 1], [0, 1]), "values": data}
    expected = math.fsum(values)
    volume = viz.grid({"v": data}, axes=grid["axes"], edges=grid["edges"])
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(grid_rays, "_native_projection", lambda: None)
            monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
        for sign in (-1, 1):
            out = off_axis_projection(grid, [2, 0.5, 0.5], [sign, 0, 0], 1, 4, 1)
            np.testing.assert_allclose(out["integral"], expected)
            np.testing.assert_allclose(out["mean"], expected / 4)
            np.testing.assert_allclose(out["coverage"], 1)
            cam = viz.Camera([2, 0.5, 0.5], [sign, 0, 0], 1, 4, 1)
            obs = viz.view(cam).integral("v", name="v_integral").mean("v", name="v_mean").apply(volume)
            np.testing.assert_allclose(obs.image("v_integral").data, expected)
            np.testing.assert_allclose(obs.image("v_mean").data, expected / 4)
    direct = grid_ray(grid, [0, 0.5, 0.5], [4, 0.5, 0.5])
    np.testing.assert_allclose(direct["integral"], expected)


def test_only_the_weighted_numerator_cancels(monkeypatch):
    data = SimArray(np.array([1e16, 1, -5e15, 1]).reshape(4, 1, 1), "K")
    weight = np.array([1.0, 1.0, 2.0, 3.0]).reshape(4, 1, 1)
    grid = {"axes": tuple("xyz"), "edges": (np.arange(5), [0, 1], [0, 1]), "values": data, "w": weight}
    for fallback in (False, True):
        if fallback:
            monkeypatch.setattr(grid_rays, "_native_projection", lambda: None)
        for sign in (-1, 1):
            out = off_axis_projection(grid, [2, 0.5, 0.5], [sign, 0, 0], 1, 4, 1, weight_field="w")
            np.testing.assert_allclose(out["mean"], 4 / 7)
            np.testing.assert_allclose(out["weight_integral"], 7)


@pytest.mark.parametrize("source", ["coverage", "flags", "host"])
def test_photometric_parameters_survive_export_or_report_ambiguous_columns(source):
    pixels = np.zeros((6, 6))
    pixels[1, 1], pixels[3, 3] = 100, 10
    detector = ImageData(pixels, units="Msol")
    settings = {f"{source}.x0": 1.5, f"{source}.y0": 1.5, "flux.x0": 3.5, "flux.y0": 3.5}
    result = fit(detector, {source: {"profile": "point"}, "flux": {"profile": "point"}}, fixed=settings, kind="mass")
    key = f"{source}.flux"
    assert result.params[key] == pytest.approx(100)
    if source == "host":
        assert result.summary()[key] == pytest.approx(100)
    else:
        with pytest.raises(ValueError, match=key):
            result.summary()
    assert result.params[key] == pytest.approx(100)


def test_ray_sum_is_the_shared_scalar_projection_contract():
    from pynbodyext.util.rays import ray_sum

    values = np.array([1e17, 4.0, -1e17, 2.0])
    assert ray_sum(np.ones(4), values) == 6
    assert ray_sum(np.ones(4), values, mean=True) == 1.5
    assert np.isnan(ray_sum(np.empty(0), np.empty(0)))
    with pytest.raises(ValueError, match="chord"):
        ray_sum(np.ones(2), values)
    with pytest.raises(ValueError, match="positive"):
        ray_sum(np.zeros(4), values)
