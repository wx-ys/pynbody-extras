"""Ellipsoid shell membership, iteration order and native input ownership."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.extensions.properties import shape


def stars(n=1600):
    rng = np.random.default_rng(731)
    sim = pynbody.new(star=n)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    sim["pos"] = SimArray((rng.normal(size=(n, 3)) * [1, 0.7, 0.35]) @ rotation, "kpc")
    sim["mass"] = SimArray(rng.uniform(0.1, 10, n), "Msol")
    return sim


def test_unscaled_positive_sample_borrows_positions_and_fallback_preserves_input(monkeypatch):
    sim = stars()
    xyz = np.asarray(sim["pos"])
    original = xyz.copy()
    borrowed = []

    def decline(points, *_):
        borrowed.append(np.shares_memory(xyz, points))
        return None

    monkeypatch.setattr(shape, "_native_selector", lambda: decline)
    calc = shape.EllipsoidProfile(Bin1D("r", edges=[0, 2, 6]), max_iterations=6)
    result = calc(sim)
    assert len(borrowed) == result["iterations"].sum() > 0 and all(borrowed)
    np.testing.assert_array_equal(xyz, original)


@pytest.mark.parametrize("shell", ["major", "volume"])
def test_each_native_selection_and_fit_match_numpy(monkeypatch, shell):
    require_native()
    select = shape._native_selector()
    assert select is not None
    sim = stars()
    sim["mass"][::31] = 0
    sim["r"] = SimArray(np.linalg.norm(np.asarray(sim["pos"]), axis=1) * 1000, "pc")
    view = sim[np.r_[np.arange(len(sim)), 3, 3, 9]]
    original = sim["pos"].copy()
    calls = []

    def checked(xyz, frame, ratios, low, high, factor):
        rows = select(xyz, frame, ratios, low, high, factor)
        assert rows is not None
        radius = np.hypot.reduce((xyz @ frame) / ratios, axis=1) * factor
        np.testing.assert_array_equal(rows, np.flatnonzero((radius >= low) & (radius < high)))
        calls.append(rows.size)
        return rows

    calc = shape.EllipsoidProfile(
        Bin1D("r", edges=[0, 700, 1500, 3000, 12000], include_rightmost=False), shell=shell, max_iterations=18
    )
    monkeypatch.setattr(shape, "_native_selector", lambda: checked)
    fit = calc(view)
    assert fit["iterations"].sum() == len(calls) > 4
    monkeypatch.setattr(shape, "_native_selector", lambda: None)
    reference = calc(view)
    for field in ("r_min", "r_max", "count", "iterations", "converged", "b_over_a", "c_over_a", "axes"):
        np.testing.assert_array_equal(fit[field], reference[field])
    np.testing.assert_array_equal(sim["pos"], original)


def test_native_strides_zero_radius_and_ambiguous_edges():
    require_native()
    select = shape._native_selector()
    assert select is not None
    points = np.zeros((8, 6))[::-2, ::2]
    points[:, 0] = [0, 0.5, 1, 2]
    points.flags.writeable = False
    frame, ratios = np.eye(3), np.ones(3)
    np.testing.assert_array_equal(select(points, frame, ratios, 0, 1.5, 1), [0, 1, 2])
    for edge in (1, np.nextafter(1.0, 0), np.nextafter(1.0, 2)):
        assert select(points, frame, ratios, 0, edge, 1) is None
        assert select(points, frame, ratios, edge, 3, 1) is None
    for scale in (1e-180, 1e180):
        assert select(points * scale, frame, ratios, 0, scale, 1) is None
    assert select(points, frame, np.array([1, 1, 1e-14]), 0, 1.5, 1) is None
    with pytest.raises(ValueError):
        select(points[:, :2], frame, ratios, 0, 1, 1)
    with pytest.raises(ValueError):
        select(points, frame[:2], ratios, 0, 1, 1)
    with pytest.raises(ValueError):
        select(points, frame, ratios[:2], 0, 1, 1)
