"""Spectral lines, finite sampling, frames, resonances and candidate families."""

import json

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, ValueCodec
from pynbodyext.properties import (
    FrequencyMap,
    OrbitFrequencies,
    OrbitIntegration,
    PotentialExpansion,
    fit_potential,
    frequency_map,
    naff,
)

FACTOR = units.Unit("km s^-1 kpc^-1").ratio("Myr^-1")


def test_complex_naff_multiple_signed_off_grid_components_and_reconstruction():
    dt = 0.25
    t = np.arange(2101) * dt
    frequency = np.array([0.0712549, -0.02291384, 0.52157])
    c = np.array([2.5 + 1j, -0.1 + 0.4j, 0.01 - 0.001j])
    series = 12 + (np.exp(2j * np.pi * t[:, None] * frequency) @ c)
    result = naff(series, dt=SimArray(dt / 1000, "Gyr"), n_terms=3)
    np.testing.assert_allclose(result["frequency"], frequency, rtol=1e-9)
    np.testing.assert_allclose(result["omega"], frequency * 2 * np.pi / FACTOR, rtol=1e-9)
    np.testing.assert_allclose(result["coefficient"], c, atol=1e-8)
    assert result["residual_rms"] < 1e-8
    np.testing.assert_allclose(naff(series[::-1], dt=-dt, n_terms=3)["frequency"], frequency, rtol=1e-9)


def test_real_naff_joint_projection_offset_units_phase_and_no_ghost_line():
    t = np.arange(2000) * 0.4
    y = SimArray(101 + 3 * np.cos(2 * np.pi * 0.027323 * t + 0.92) + 0.55 * np.sin(2 * np.pi * 0.03712 * t), "kpc")
    result = naff(y, dt=0.4, n_terms=4, window_order=1)
    assert result["amplitude"].units == units.kpc
    np.testing.assert_allclose(result["amplitude"][:2], [3, 0.55], atol=1e-8)
    np.testing.assert_allclose(result["frequency"][:2], [0.027323, 0.03712], rtol=1e-9)
    np.testing.assert_allclose(result["phase"][:2], [0.92, -np.pi / 2], atol=1e-8)
    assert np.isnan(result["frequency"][2:]).all()
    assert np.isnan(naff(np.ones(100))["frequency"]).all()
    assert np.isnan(naff((-1.0) ** np.arange(100))["frequency"]).all()


def test_resonance_ratios_and_two_disjoint_windows():
    omega = np.array([40.0, 60.0, 110.0])
    t = np.arange(8193) * 0.5
    pos = np.cos(t[:, None] * FACTOR * omega)
    sample = {"position": SimArray(pos * 1000, "pc"), "time": SimArray(t / 1000, "Gyr")}
    result = frequency_map(sample, max_order=6, tolerance=1e-6)
    assert isinstance(result, FrequencyMap)
    assert result.frame == "inertial"
    np.testing.assert_allclose(result.omega, [omega], rtol=1e-9)
    np.testing.assert_allclose(result.ratios, [[4 / 11, 6 / 11]], rtol=1e-9)
    assert result.diffusion[0] < 1e-9
    assert [3, -2, 0] in result.resonances[0].tolist()
    assert "family" not in result
    assert result.window_samples == 4096
    first = pos.copy()
    first[len(t) // 2 + 1 :, 1] = np.cos(t[len(t) // 2 + 1 :] * FACTOR * 66)
    change = frequency_map({"position": first, "time": t})
    np.testing.assert_allclose(change.omega_first[0, 1], 60, rtol=1e-9)
    np.testing.assert_allclose(change.omega_last[0, 1], 66, rtol=1e-9)
    np.testing.assert_allclose(change.diffusion[0], 0.10, atol=1e-8)


def test_partial_and_degenerate_axes_stay_missing_and_do_not_create_resonances():
    time = np.arange(2048)
    s = np.sin(0.1 * time)
    pos = np.stack([np.column_stack([s, s * 0, s * 0]), np.zeros((len(s), 3))], axis=1)
    result = frequency_map({"time": time, "position": pos})
    assert np.isnan(result.omega[:, 1:]).all()
    assert np.isnan(result.ratios).all()
    assert np.isnan(result.diffusion[1])
    assert all(len(ks) == 0 for ks in result.resonances)
    too_short = frequency_map({"time": time, "position": np.column_stack([np.sin(0.004 * time)] * 3)})
    assert np.isnan(too_short.omega).all()
    assert np.isnan(too_short.diffusion).all()


def test_frequency_map_calculator_and_portable_replay():
    field = PotentialExpansion(1.0, nmax=0, lmax=0)
    calc = OrbitIntegration([2, 0, 0], [0, 95, 0], source=field, dt=1.0, steps=2048)
    reader = OrbitFrequencies(source=calc, n_terms=2, max_order=5)
    assert CalculatorBase.from_key(reader.signature_key).signature_key == reader.signature_key
    track = fit_potential([[2, 0, 0]], [1e10], scale_radius=1.0, nmax=0, lmax=0).integrate(
        [2, 0, 0], [0, 95, 0], dt=1.0, steps=2048
    )
    codec = ValueCodec(portable_only=True)
    result = codec.decode(json.loads(json.dumps(codec.encode(reader.process(track)))))
    assert isinstance(result, FrequencyMap)
    assert result.lines.shape == (1, 3, 2)
    np.testing.assert_allclose(result.omega, track.frequency_map().omega, rtol=2e-4, equal_nan=True)
    assert result.omega.units == units.Unit("km s^-1 kpc^-1")


@pytest.mark.parametrize(
    "kw", [{"n_terms": 0}, {"dt": 0}, {"dt": True}, {"window_order": -1}, {"n_terms": 1.5}, {"min_cycles": -0.5}]
)
def test_bad_naff_options(kw):
    with pytest.raises(ValueError):
        naff(np.arange(64), **kw)


@pytest.mark.parametrize(
    "series", [np.arange(4), np.arange(128).reshape(2, 64), np.full(100, np.nan), np.ma.masked_all(32)]
)
def test_invalid_series(series):
    with pytest.raises(ValueError):
        naff(series)


def test_irregular_or_duplicate_times_fail():
    t = np.arange(512, dtype=float)
    t[75] += 0.1
    with pytest.raises(ValueError, match="uniform"):
        frequency_map({"time": t, "position": np.zeros((len(t), 3))})
    with pytest.raises(ValueError):
        frequency_map({"time": t * 0, "position": np.zeros((len(t), 3))})


@pytest.mark.parametrize("scale", [1e-180, 1e180])
def test_line_refinement_is_invariant_to_amplitude_scale(scale):
    t = np.arange(513)
    signal = scale * (0.3 + np.sin(0.321 * t) + 0.08 * np.cos(0.13 * t))
    result = naff(signal, n_terms=2)
    np.testing.assert_allclose(np.asarray(result["frequency"]) * 2 * np.pi, [0.321, 0.13], rtol=1e-10)
    np.testing.assert_allclose(result["amplitude"] / scale, [1.0, 0.08], atol=1e-10)
    np.testing.assert_allclose(result["offset"] / scale, 0.3, rtol=1e-9)
    assert result["residual_rms"] / scale < 1.0e-10


def test_line_reconstruction_with_negative_sample_interval():
    t = -0.25 * np.arange(501)
    wave = np.cos(2 * np.pi * 0.1432 * t + 0.1)
    result = naff(wave, dt=-0.25)
    np.testing.assert_allclose(result["frequency"], [0.1432], rtol=1.0e-10)
    np.testing.assert_allclose(result["phase"], [0.1], atol=1.0e-9)


def test_plot_uses_map_coordinates_and_explicit_axes():
    from matplotlib.figure import Figure

    t = np.arange(1024)
    data = frequency_map({"time": t, "position": np.cos(t[:, None] * [0.1, 0.2, 0.3])})
    ax = Figure().subplots()
    points = data.plot(ax, s=8)
    np.testing.assert_allclose(points.get_offsets(), data.ratios)
    assert points.axes is ax
    assert data.plot(ax, color="navy").get_array() is None


def test_two_window_line_exchange_keeps_raw_drift_and_peaks():
    time = np.arange(4096.0)
    a, b = np.cos(0.113 * time), np.cos(0.1942 * time + 0.4)
    series = np.where(time < 2048, a + 0.4 * b, 0.3 * a + b)
    data = {"time": time, "position": np.stack([series, a, 0 * a], axis=-1)}
    result = frequency_map(data, n_terms=2)
    np.testing.assert_allclose(result.lines_first[0, 0] * FACTOR, [0.113, 0.1942], rtol=1e-8)
    np.testing.assert_allclose(result.lines_last[0, 0] * FACTOR, [0.1942, 0.113], rtol=1e-8)
    np.testing.assert_allclose(result.amplitudes_first[0, 0], [1.0, 0.4], atol=1e-8)
    np.testing.assert_allclose(result.amplitudes_last[0, 0], [1.0, 0.3], atol=1e-8)
    assert result.possible_line_switch.tolist() == [[True, False, False]]
    assert result.diffusion[0] == pytest.approx(0.1942 / 0.113 - 1)
    assert not frequency_map(data).possible_line_switch.any()
    assert result.n_terms == 2 and result.sample_count == len(time)
    changed = np.where(time < 2048, a + 0.4 * np.cos(0.31 * time), 0.3 * a + b)
    unrelated = frequency_map({"time": time, "position": np.stack([changed, a, 0 * a], axis=-1)}, n_terms=2)
    assert not unrelated.possible_line_switch.any()


def test_repeat_comparison_retains_raw_change_and_distinguishes_line_rank():
    t = np.arange(2049.0)
    x, y = np.cos(0.113 * t), np.cos(0.1942 * t + 0.4)
    first = frequency_map({"time": t, "position": np.column_stack((x + 0.8 * y, y, x))}, n_terms=3)
    later = frequency_map({"time": t[::2], "position": np.column_stack((0.8 * x + y, y, x))[::2]}, n_terms=2)
    later["lines"] = later.lines.in_units("Myr^-1")
    later["sample_interval"] = later.sample_interval.in_units("Gyr")
    result = first.compare(later)
    assert result["possible_line_switch"].tolist() == [[True, False, False]]
    assert result["agree"].tolist() == [False]
    np.testing.assert_allclose(result["relative_change"], [[0.1942 / 0.113 - 1, 0, 0]], atol=1e-8)
    assert result["max_relative_change"][0] == pytest.approx(0.1942 / 0.113 - 1)
    assert first.compare(later, axes="yz")["agree"].all()
    unrelated = frequency_map({"time": t, "position": np.column_stack((y, y, x))}, n_terms=2)
    assert not first.compare(unrelated)["possible_line_switch"].any()


def test_repeat_comparison_planar_missing_lines_and_incompatible_frames():
    t = np.arange(1025.0)
    q = np.stack([np.cos(0.1 * t), np.sin(0.1 * t), np.zeros_like(t)], axis=-1)
    v = np.stack([-np.sin(0.1 * t), np.cos(0.1 * t), np.zeros_like(t)], axis=-1)
    planar = frequency_map({"time": t, "position": q, "velocity": v}, classify=True)
    full = planar.compare(planar)
    assert np.isnan(full["max_relative_change"][0])
    assert not full["agree"][0]
    assert full["family"].tolist() == ["unclassified"]
    pair = planar.compare(planar, axes="xy")
    assert pair["agree"][0] and pair["family"].tolist() == ["tube"]
    with pytest.raises(ValueError, match="axes"):
        planar.compare(planar, axes="xx")
    with pytest.raises(ValueError, match="tolerance"):
        planar.compare(planar, tolerance=-0.1)
    with pytest.raises(ValueError, match="orbit"):
        planar.compare(frequency_map({"time": t, "position": np.stack([q, q], axis=1)}))
    rotated = frequency_map({"time": t, "position": q, "pattern_speed": 15})
    turn = frequency_map({"time": t, "position": q, "pattern_speed": 15}, bar_angle="360 deg")
    assert rotated.compare(turn, axes="xy")["agree"].all()
    with pytest.raises(ValueError, match="frame"):
        rotated.compare(frequency_map({"time": t, "position": q, "pattern_speed": 15}, bar_angle=0.001))
    with pytest.raises(ValueError, match="frame"):
        planar.compare(rotated)
    with pytest.raises(ValueError, match="frame"):
        rotated.compare(frequency_map({"time": t, "position": q, "pattern_speed": 13}))


def test_planar_frequency_plot_does_not_require_vertical_motion():
    from matplotlib.figure import Figure

    t = np.arange(1024.0)
    data = frequency_map({"time": t, "position": np.column_stack([np.cos(0.11 * t), np.cos(0.21 * t), 0 * t])})
    ax = Figure().subplots()
    points = data.plot(ax, plane="xy")
    np.testing.assert_allclose(points.get_offsets(), [[0.11 / FACTOR, 0.21 / FACTOR]], rtol=1e-8)
    assert ax.get_xlabel() and ax.get_ylabel()
    with pytest.raises(ValueError, match="plane"):
        data.plot(ax, plane="unknown")


def test_cylindrical_map_uses_signed_field_frame_lines_without_classification():
    from matplotlib.figure import Figure

    t = np.arange(2048.0)
    phase = t * (2 * np.pi / len(t))
    speed = 5 * phase[1] / FACTOR
    radius = 2 + 0.25 * np.cos(40 * phase)
    z = 0.3 * np.sin(50 * phase)
    xy = radius[:, None] * np.exp(1j * phase[:, None] * [25, -15])
    q = np.stack((xy.real, xy.imag, np.broadcast_to(z[:, None], xy.shape)), axis=-1)
    data = {"time": t, "position": q, "pattern_speed": speed}
    result = frequency_map(data, cylindrical=True)
    assert "family" not in result
    np.testing.assert_allclose(result.omega_R, [8 * speed, 8 * speed], rtol=1e-8)
    np.testing.assert_allclose(result.omega_phi, [4 * speed, -4 * speed], rtol=1e-8)
    expected = [[0.5, 1.25], [-0.5, 1.25]]
    np.testing.assert_allclose(result.cylindrical_ratios, expected, rtol=1e-8)
    ax = Figure().subplots()
    np.testing.assert_allclose(result.plot(ax, plane="cylindrical").get_offsets(), expected, rtol=1e-8)
    inertial = frequency_map(data, cylindrical=True, frame="inertial")
    np.testing.assert_allclose(inertial.omega_phi, [5 * speed, -3 * speed], rtol=1e-8)
    rev = dict(data, time=t[::-1], position=q[::-1])
    np.testing.assert_allclose(frequency_map(rev, cylindrical=True).cylindrical_ratios, expected, rtol=1e-8)
    with pytest.raises(ValueError, match="cylindrical"):
        frequency_map(data).plot(ax, plane="cylindrical")
    with pytest.raises(ValueError, match="cylindrical"):
        frequency_map(data, cylindrical=1)


def test_circular_orbit_has_no_radial_denominator_and_cylindrical_options_replay():
    t = np.arange(2048.0)
    data = {"time": t, "position": np.column_stack([np.cos(0.14 * t), np.sin(0.14 * t), t * 0])}
    source = OrbitIntegration([1, 0, 0], [0, 60, 0], dt=1, steps=2047, source=PotentialExpansion())
    reader = OrbitFrequencies(source=source, cylindrical=True)
    copy = CalculatorBase.from_key(reader.signature_key)
    assert copy.cylindrical
    result = copy.process(data)
    assert np.isnan(result.omega_R).all() and np.isnan(result.cylindrical_ratios).all()
    assert float(result.omega_phi[0]) == pytest.approx(0.14 / FACTOR)
