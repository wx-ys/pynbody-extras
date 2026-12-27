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
    options = {"axis_ratio": 0.74, "pa_deg": 38, "apertures": np.linspace(0.01, 9, 63)}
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


def test_extreme_velocity_scale_retains_the_numpy_path():
    require_native()
    from pynbodyext import _native

    stars = pynbody.new(star=8)
    positions = np.repeat([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0]], 2, axis=0)
    stars["pos"] = SimArray(positions, "kpc")
    stars["mass"] = SimArray(np.ones(8), "Msol")
    stars["vel"].units = "km s^-1"
    scale = 1e100
    stars["vz"][:] = scale * (positions[:, 0] * 2 + np.tile([-1, 1], 4))
    assert (
        _native.projected_moments(
            np.arange(8, dtype=np.intp), np.arange(0, 9, 2, dtype=np.intp), stars["mass"], stars["vz"], 0.0
        )
        is None
    )
    grid = Bin1D("x", -1.5, 1.5, 3) @ Bin1D("y", -1.5, 1.5, 3)
    result = ProjectedKinematics(grid)(stars)
    use = result["weight"] > 0
    np.testing.assert_allclose(result["dispersion"][use], scale)
    np.testing.assert_allclose(result["apertures"]["lambda_r"], 2 / (np.sqrt(5) + 1))
    np.testing.assert_allclose(result["apertures"]["v_over_sigma"], np.sqrt(2))


def test_outer_pixel_cannot_set_the_velocity_origin_of_inner_apertures():
    require_native()
    x, y = np.indices((7, 7)) - 3
    s = pynbody.new(star=x.size)
    s["pos"] = SimArray(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], "kpc")
    s["mass"] = SimArray(np.ones(x.size), "Msol")
    s["vel"].units = "km s^-1"
    s["vz"][:] = (x + 2 * y).ravel()
    s["vz"][0] = 1e19
    grid = Bin1D("x", -3.5, 3.5, 7) @ Bin1D("y", -3.5, 3.5, 7)
    inner = ProjectedKinematics(grid, apertures=[1.5, 2])(s)["apertures"]
    together = ProjectedKinematics(grid, apertures=[1.5, 2, 4.25])(s)["apertures"]
    np.testing.assert_allclose(inner["kinematic_pa_deg"], np.degrees(np.arctan2(2, 1)))
    np.testing.assert_array_equal(together["kinematic_pa_deg"][:2], inner["kinematic_pa_deg"])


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


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("gradient", [0.0, 1.0 / 32])
def test_cold_pixels_preserve_a_known_velocity_plane(monkeypatch, native, gradient):
    if native:
        require_native()
    else:
        original = deps._native_symbol
        monkeypatch.setattr(
            deps,
            "_native_symbol",
            lambda name, default=None: None
            if name in ("projected_moments", "kinematic_apertures")
            else original(name, default),
        )

    x, y = np.indices((5, 5)) - 2
    expected = 1.0e12 + gradient * (x + 2 * y)
    samples = 11
    n = x.size * samples
    stars = pynbody.new(star=n)
    stars["pos"] = SimArray(np.repeat(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)], samples, axis=0), "kpc")
    stars["mass"] = SimArray(np.random.default_rng(251).lognormal(size=n), "Msol")
    stars["vel"] = SimArray(np.zeros((n, 3)), "km s^-1")
    stars["vz"][:] = np.repeat(expected.ravel(), samples)
    # One tracer in every pixel carries no weight and must not set the origin.
    stars["mass"][::samples] = 0
    stars["vz"][::samples] = -1.0e12
    grid = Bin1D("x", -2.5, 2.5, 5) @ Bin1D("y", -2.5, 2.5, 5)
    projected = ProjectedKinematics(grid, apertures=[1.5, 2, 3])(stars)
    np.testing.assert_array_equal(projected["velocity"], expected)
    np.testing.assert_array_equal(projected["dispersion"], 0)
    angles = projected["apertures"]["kinematic_pa_deg"]
    if gradient:
        np.testing.assert_allclose(angles, np.degrees(np.arctan2(2, 1)), rtol=0, atol=1e-10)
    else:
        assert np.isnan(angles).all()


def test_opposed_streams_preserve_a_small_mean():
    require_native()
    from pynbodyext import _native

    rows = np.arange(3, dtype=np.intp)
    offsets = np.array([0, 3], dtype=np.intp)
    speeds = np.array([-1.0e16, 1.0e16, 1.0])
    _, velocity, _ = _native.projected_moments(rows, offsets, np.ones(3), speeds, 0.0)
    assert velocity[0] == 1 / 3


def test_a_heavy_central_tracer_does_not_shift_two_fast_opposed_streams():
    require_native()
    from pynbodyext import _native
    from pynbodyext.kernels.moments import grouped_velocity_moments

    rows = np.arange(3, dtype=np.intp)
    offsets = np.array([0, 3], dtype=np.intp)
    speeds = np.array([-1e12, 1e12, 0.45])
    weights = np.array([1.0, 1.0, 4.0])
    _, velocity, _ = _native.projected_moments(rows, offsets, weights, speeds, 0.0)
    other, _ = grouped_velocity_moments(speeds, np.zeros(3, dtype=np.intp), weights, 1)
    np.testing.assert_allclose([velocity[0], other[0]], 0.3, rtol=1e-15, atol=0)
