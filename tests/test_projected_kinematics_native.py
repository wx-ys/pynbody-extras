"""Cross-check borrowed particle columns and cumulative apertures against NumPy."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.properties import ProjectedKinematics
from pynbodyext.util import deps


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("offset", [0, 1e12])
def test_native_and_fallback_agree_on_cold_streams_and_cumulative_apertures(dtype, offset, monkeypatch):
    require_native()
    rng = np.random.default_rng(151)
    n = 11000
    s = pynbody.new(star=n)
    s["pos"] = SimArray(rng.normal(size=(n, 3)) * 3, "kpc", dtype=dtype)
    s["mass"] = SimArray(rng.lognormal(size=n), "Msol", dtype=dtype)
    s["mass"][::7] = 0
    s["vel"] = SimArray(rng.normal(size=(n, 3)), "km s^-1", dtype=dtype)
    s["vz"] += 70 * s["x"].view(np.ndarray) - 31 * s["y"].view(np.ndarray) + offset
    before = np.array(s["vel"])
    xy = Bin1D("x", edges=np.linspace(-6, 6, 68) ** 3 / 36) @ Bin1D("y", -5, 5, 47)
    options = dict(axis_ratio=0.74, pa_deg=38, apertures=np.linspace(0.01, 9, 63))
    original = deps._native_symbol
    calls = []

    def spy(name, default=None):
        function = original(name, default)
        if name not in ("projected_moments", "kinematic_apertures") or function is None:
            return function

        def run(*args, **kwargs):
            result = function(*args, **kwargs)
            if result is not None:
                calls.append(name)
            return result

        return run

    monkeypatch.setattr(deps, "_native_symbol", spy)
    actual = ProjectedKinematics(xy, **options)(s)
    assert calls == ["projected_moments", "kinematic_apertures"]
    monkeypatch.setattr(
        deps, "_native_symbol", lambda name, default=None: None if name in calls else original(name, default)
    )
    expected = ProjectedKinematics(xy, **options)(s)
    for key in ("count", "weight", "velocity", "dispersion", "v_rms"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)
    for key, values in expected["apertures"].items():
        np.testing.assert_allclose(actual["apertures"][key], values, rtol=1e-10, atol=1e-9, err_msg=key)
    np.testing.assert_array_equal(s["vel"], before)


def test_csr_order_strides_zero_weights_and_native_validation():
    require_native()
    from pynbodyext import _native

    solve = _native.projected_moments
    rows = np.array([2, 1, 0, 3], dtype=np.intp)
    offsets = np.array([0, 0, 3, 4], dtype=np.intp)
    speed = np.array([55, 2, 100, 6], dtype=np.float32)[::-1]
    flux = np.array([0, 3, 0, 1], dtype=float)[::-1]
    flux.flags.writeable = speed.flags.writeable = False
    weight, velocity, sigma = solve(rows, offsets, flux, speed, 1.0)
    np.testing.assert_allclose(weight, [0, 4, 0])
    np.testing.assert_allclose(velocity, [np.nan, 2, np.nan])
    np.testing.assert_allclose(sigma, [np.nan, np.sqrt(3), np.nan])
    for invalid in ([-1, 2, 0, 3], [0, 1, 4, 2]):
        with pytest.raises(ValueError):
            solve(np.array(invalid, dtype=np.intp), offsets, flux, speed, 0.0)
    with pytest.raises(ValueError):
        solve(rows, np.array([0, 3, 1, 4], dtype=np.intp), flux, speed, 0.0)
    with pytest.raises(ValueError):
        solve(rows, offsets, flux[:-1], speed, 0.0)


@pytest.mark.parametrize("largest", [65535, 65536])
@pytest.mark.parametrize("rejected", [False, True])
def test_dense_sort_keys_preserve_full_width_csr_order(monkeypatch, largest, rejected):
    from pynbodyext.kernels.intervals import stable_rows

    labels = np.random.default_rng(74).integers(0, largest + 1, 80000, dtype=np.intp)
    labels[1::17] = largest
    if rejected:
        labels[::3] = -1
    valid = labels >= 0
    keep = np.flatnonzero(valid)
    expected = keep[np.argsort(labels[keep], kind="stable")]
    original = np.argsort
    widths = []

    def record(keys, **options):
        widths.append(keys.itemsize)
        return original(keys, **options)

    monkeypatch.setattr(np, "argsort", record)
    counts, rows = stable_rows(labels, valid, largest + 1)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(counts, np.bincount(labels[valid], minlength=largest + 1))
    assert rows.dtype == np.intp
    if largest == 65535:
        assert widths == [2]
