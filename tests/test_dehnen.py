"""Single-snapshot bar speed, including radial flux and statistical errors."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, PropertyBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.extensions.properties.bar_pattern_speed import _Sample, find_region, propagate_errors, window_moments
from pynbodyext.properties import DehnenBar, DehnenResult


def test_named_bar_module_keeps_the_public_calculator_identity():
    from pynbodyext.extensions.properties import bar_pattern_speed

    assert bar_pattern_speed.DehnenBar is DehnenBar
    assert bar_pattern_speed.DehnenResult is DehnenResult
    assert DehnenBar.signature_name == "pynbodyext.properties.DehnenBar"
    calc = DehnenBar(region=(0, 3))
    assert isinstance(CalculatorBase.from_key(calc.signature_key), DehnenBar)


@pytest.mark.parametrize("analysis", ["fft", "direct"])
def test_terminal_singleton_rank_does_not_invalidate_automatic_diagnostics(analysis):
    # An outer particle beyond the dex cut can be left alone at the end.
    x = np.r_[np.linspace(1.0, 1.01, 256), 3.0]
    y = np.zeros_like(x)
    sim = sample(x, y, y, 2 * x, np.ones_like(x))
    result = DehnenBar(min_bin_particles=101, analysis=analysis, diagnostics=True)(sim)
    assert not result.detected
    assert result.disc["stop"][-1] == len(sim)
    assert np.isfinite(result.disc["radius"]).all()
    assert np.all(result.disc["stop"] - result.disc["start"] >= 2)


def test_nearly_rigid_rotation_keeps_small_resolved_rate_error():
    x = np.ones(100)
    y = np.zeros_like(x)
    speed = 1000 + np.tile([-1e-6, 1e-6], 50)
    mass = np.repeat(np.linspace(1, 2, 50), 2)
    sim = sample(x, y, y, speed, mass)
    result = DehnenBar(region=(0, 2, 1), diagnostics=True)(sim)
    assert result.pattern_speed == pytest.approx(1000)
    expected = np.std((speed - 1000) * mass / mass.mean(), ddof=1) / np.sqrt(len(speed))
    assert result.pattern_speed_error == pytest.approx(expected, rel=1e-6)
    assert propagate_errors(result.moments)["pattern_speed_error"] == pytest.approx(expected, rel=1e-6)


def test_perfect_rigid_rotation_has_no_rate_variance_at_arbitrary_angles():
    phi = np.linspace(-0.5, 0.5, 75)
    z = np.linspace(0.2, 2, len(phi)) * np.exp(1j * phi)
    v = 1j * 70 * z
    sim = sample(z.real, z.imag, v.real, v.imag, np.ones_like(phi))
    result = DehnenBar(region=(0, 3, 1))(sim)
    assert result.pattern_speed == pytest.approx(70)
    assert result.angle_error > 0
    assert result.pattern_speed_error == 0
    assert np.isnan(result.angle_speed_correlation)


def sample(x, y, vx, vy, mass):
    sim = pynbody.new(star=len(mass))
    zeros = np.zeros_like(x)
    sim["pos"] = SimArray(np.c_[x, y, zeros], "kpc")
    sim["vel"] = SimArray(np.c_[vx, vy, zeros], "km s^-1")
    sim["mass"] = SimArray(mass, "Msol")
    return sim


def bar():
    rng = np.random.default_rng(41)
    n = 100_000
    r = rng.uniform(0.1, 6, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    x, y = r * np.cos(phi), r * np.sin(phi)
    mass = 1 + np.where((r > 0.55) & (r < 5.1), 0.75 * np.cos(2 * (phi - 0.3)), 0)
    return sample(x, y, -10 * y + rng.normal(size=n), 10 * x + rng.normal(size=n), mass)


@pytest.mark.parametrize(
    "analysis, expected",
    [
        ("fft", [1.960752949, 0.299419129, 0.004238084, 10.003410196, 0.005346948, 0.011866092]),
        ("direct", [3.221606445, 0.304358216, 0.004538332, 10.002864864, 0.004985601, 0.004395465]),
    ],
)
def test_automatic_region_and_errors_against_pattern_speed_063(analysis, expected):
    # External comparison, seed and reference command in SPIKE-0006/handoff.md.
    calc = DehnenBar(analysis=analysis, diagnostics=True)
    assert isinstance(calc, PropertyBase)
    assert (calc.signature_key == DehnenBar(diagnostics=True).signature_key) == (analysis == "fft")
    assert get_type_hints(calc.calculate)["return"] is DehnenResult
    assert get_type_hints(DehnenResult)["angle_error"] is SimArray
    result = CalculatorBase.from_key(calc.signature_key)(bar())
    assert result.detected and result.method == "dehnen"
    assert result.selection == analysis
    assert result.count == 81702
    np.testing.assert_allclose([result.R0, result.R1], [0.510285089, 5.326921621], atol=1e-9)
    observed = [
        result.Rm,
        result.angle,
        result.angle_error,
        result.pattern_speed,
        result.pattern_speed_error,
        result.angle_speed_correlation,
    ]
    np.testing.assert_allclose(observed, expected, atol=1e-9, rtol=1e-9)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(result))
    assert isinstance(saved, DehnenResult)
    table = saved.disc
    assert table["amplitude"].shape == (137, 6)
    assert np.all(table["stop"][:-1] > table["start"][1:])
    assert ("angle_error" in table) == (analysis == "direct")
    if analysis == "direct":
        np.testing.assert_allclose(table["amplitude_error"][0, 1], 0.011152406052995856)
        np.testing.assert_allclose(table["angle_error"].in_units("rad")[0, 1], 0.2954472228288394)
    table["radius"] = table["radius"].in_units("pc")
    table["angle"] = table["angle"].in_units("deg")
    region = find_region(table, calc)
    assert region["stop"] - region["start"] == result.count
    np.testing.assert_allclose(region["Rm"], result.Rm)
    stricter = DehnenBar(analysis=analysis, min_bar_particles=82000)
    assert find_region(table, stricter)["reason"] == "too_few_particles"
    assert find_region(table, DehnenBar(min_bar_dex=1.1))["reason"] == "short_region"
    assert find_region(table, DehnenBar(max_radius_median=0.001))["reason"] == "no_search_window"
    assert saved.moments["covariance"].shape == (5, 5)
    replay = propagate_errors(saved.moments)
    original = propagate_errors({key: value for key, value in saved.moments.items() if key != "rotating"})
    for key in ("angle", "pattern_speed", "angle_error", "pattern_speed_error", "angle_speed_correlation"):
        np.testing.assert_allclose(replay[key], result[key])
        np.testing.assert_allclose(original[key], result[key], atol=1e-10)


@pytest.mark.parametrize("sign", [1, -1])
def test_fixed_window_with_radial_flux_matches_difference_of_angles(sign):
    n = 1024
    phi = np.tile(2 * np.pi * np.arange(n) / n, 4)
    r = np.repeat([0.7, 1.1, 1.7, 2.1], n)
    mass = 1 + 0.6 * np.cos(2 * phi)
    x, y = r * np.cos(phi), r * np.sin(phi)
    dr = sign * np.sin(2 * phi) / r * np.repeat([1.0, -1.0, 1.0, -1.0], n)
    vx, vy = dr * np.cos(phi) - 10 * y, dr * np.sin(phi) + 10 * x
    sim = sample(x, y, vx, vy, mass)
    sim["pos"].convert_units("pc")
    sim["vel"].convert_units("m s^-1")
    result = DehnenBar(region=(0, 3, 1.5))(sim)
    assert result.detected
    assert result.selection == "fixed"
    assert 0 <= result.angle < np.pi
    assert "disc" not in result and "moments" not in result

    def orientation(t):
        z = x + 1j * y + t * (vx + 1j * vy)
        centre = float(result.Rm.in_units("kpc"))
        edge = np.where(abs(z) < centre, float(result.R0), float(result.R1))
        q = (abs(z) ** 2 - centre**2) / (edge**2 - centre**2)
        weight = np.where(q < 1, (1 - q) ** 2 * (1 + 2 * q), 0)
        return np.angle(np.sum(mass * weight * (z / abs(z)) ** 2)) / 2

    h = 1e-7
    speed = result.pattern_speed.in_units("km s^-1 kpc^-1")
    np.testing.assert_allclose(speed, (orientation(h) - orientation(-h)) / (2 * h), rtol=1e-9)
    np.testing.assert_allclose(speed, 10 - sign * 0.060703826, atol=1e-9)
    np.testing.assert_allclose(result.pattern_speed_error.in_units("km s^-1 kpc^-1"), 0.022790334, atol=1e-9)


def test_no_detection_and_degenerate_cases():
    x = np.linspace(1, 3, 501)
    y = np.zeros_like(x)
    sim = sample(x, y, y, -2 * x, np.ones_like(x))
    result = DehnenBar()(sim)
    assert not result.detected and result.reason == "too_few_particles" and np.isnan(result.angle)
    result = DehnenBar(region=(0, 4))(sim)
    assert result.detected
    np.testing.assert_allclose(result.pattern_speed, -2)
    assert result.angle_error == 0 and result.pattern_speed_error == 0
    assert np.isnan(result.angle_speed_correlation)
    assert not DehnenBar(region=(0, 0.5))(sim).detected
    # Uniform azimuth cancels the selected harmonic even in the smooth window.
    x = np.tile([1.0, 0.0, -1.0, 0.0], 50)
    y = np.roll(x, 1)
    symmetric = sample(x, y, -y, x, np.ones_like(x))
    result = DehnenBar(region=(0, 2))(symmetric)
    assert not result.detected and result.reason == "weak_signal"
    assert np.isnan(result.pattern_speed_error)


def test_no_orientation_from_higher_even_modes_alone():
    # With a strong m=4 pattern and no m=2 signal, a bar angle cannot be assigned.
    # Keep every rank boundary, including all three overlap levels, on a
    # complete quartet. Partial quartets would have a genuine m=2 residual.
    radius = np.repeat(np.linspace(0.5, 6, 1600), 4)
    x = np.tile([1, 0, -1, 0], 1600) * radius
    y = np.tile([0, 1, 0, -1], 1600) * radius
    data = sample(x, y, -y, x, np.ones_like(x))
    calc = DehnenBar(min_bin_particles=256, max_bin_particles=256, min_bar_particles=1000, diagnostics=True)
    result = calc(data)
    assert not result.detected
    assert "moments" not in result
    np.testing.assert_allclose(result.disc["amplitude"][:, 1], 0)
    assert np.isnan(result.disc["angle"][:, 1]).all()


def test_fixed_mode_rotation_time_reversal_and_frame_mismatch():
    rng = np.random.default_rng(37)
    n = 1027
    phi = rng.uniform(-np.pi, np.pi, n)
    phase = np.exp(1j * phi)
    z = phase * np.linspace(0.1, 5.1, n)
    mass = 1 + 0.8 * np.cos(3 * (phi - 1.8))
    v = 1j * z * 8 + phase * rng.normal(size=n)
    calc = DehnenBar(mode=3, region=(0.2, 4.1, 1.5), diagnostics=True)
    restored = CalculatorBase.from_key(calc.signature_key)
    s = sample(z.real, z.imag, v.real, v.imag, mass)
    result = restored(s)
    assert result.detected and result.mode == 3
    assert 0 <= result.angle < 2 * np.pi / 3
    z *= np.exp(0.8j)
    v *= -np.exp(0.8j)
    other = sample(z.real, z.imag, v.real, v.imag, mass)
    mirrored = calc(other)
    np.testing.assert_allclose(mirrored.angle, (float(result.angle) + 0.8) % (2 * np.pi / 3))
    np.testing.assert_allclose(mirrored.pattern_speed, -result.pattern_speed)
    np.testing.assert_allclose(mirrored.pattern_speed_error, result.pattern_speed_error)
    np.testing.assert_allclose(mirrored.angle_error, result.angle_error)
    np.testing.assert_allclose(mirrored.angle_speed_correlation, -result.angle_speed_correlation)
    with pytest.raises(ValueError, match="frame"):
        window_moments(_Sample.read(other), result.moments, mode=3)


def test_filter_axis_and_zero_mass_and_check_nonfinite_input():
    x = np.arange(6.0)
    sim = sample(x, 0 * x, 0 * x, 7 * x, [1, 1, 0, 0, 1, 1])
    calc = DehnenBar(region=(0, 10))
    result = calc(sim)
    assert result.detected and result.count == 3
    sim["mass"][1] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        calc(sim)
    sim["mass"][1] = 1
    sim["vel"][1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        calc(sim)


@pytest.mark.data
def test_agora_disc_against_pattern_speed_063(_test_data):
    # Use the same physical positions and velocities in both implementations.
    # This imposed window does not imply automatic detection of a stellar bar.
    snap = pynbody.load(_test_data / "arepo" / "agora_100.hdf5")
    snap.physical_units()
    stars = snap.star
    for key in ("pos", "vel"):
        stars[key] -= np.median(np.asarray(stars[key]), axis=0)
    result = DehnenBar(region=(0.1, 3.0, 1.5))(stars)
    assert result.count == 10150
    np.testing.assert_allclose(
        [
            result.angle,
            result.angle_error,
            result.pattern_speed,
            result.pattern_speed_error,
            result.angle_speed_correlation,
        ],
        [1.7305075517318436, 0.07517647463038095, 71.61729619953337, 12.082950767023062, 0.6455207992417076],
        rtol=1e-8,
    )
    for method in ("fft", "direct"):
        calc = DehnenBar(
            analysis=method, min_bin_particles=500, max_bin_particles=2000, min_bar_particles=1000, diagnostics=True
        )
        auto = calc(stars)
        assert not auto.detected and "moments" not in auto
        assert auto.disc["amplitude"].shape == (233, 6)
        if method == "direct":
            np.testing.assert_allclose(auto.disc["surface_density_error"][0], 60615325.82340614)
            np.testing.assert_allclose(auto.disc["amplitude_error"][0, 1], 0.03279445194527042)
            np.testing.assert_allclose(auto.disc["angle_error"][0, 1], 0.08890295936565697)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": 0},
        {"mode": True},
        {"analysis": "other"},
        {"overlap_depth": -1},
        {"max_mode": 1},
        {"min_bin_particles": 5000, "max_bin_particles": 2000},
        {"region": (2, 1)},
        {"region": (0, 1, 2)},
        {"region": (0, np.nan)},
        {"min_strength": 0.2},
        {"phase_tolerance_deg": np.inf},
        {"min_bar_particles": 1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        DehnenBar(**kwargs)
