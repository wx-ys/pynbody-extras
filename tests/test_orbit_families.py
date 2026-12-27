"""Kinematic candidate families require independent directional, geometric and spectral evidence."""

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.properties import OrbitFrequencies, OrbitIntegration, OrbitTrack, PotentialExpansion, frequency_map

RATE = units.Unit("km s^-1 kpc^-1").ratio("Myr^-1")


def sample(pattern_speed=35.0):
    t = np.arange(4096)
    u = 0.08 * t
    w = 0.122 * t
    zero = 0 * t
    # Long-axis loop, circular z-tube, box, bar-aligned prograde ellipse,
    # retrograde copy, perpendicular copy and a degenerate straight line.
    c, s, d, e = np.cos(u), np.sin(u), np.cos(w), np.sin(w)
    data = np.array(
        [
            [zero, c, s],
            [c, s, zero],
            [c, d, zero],
            [c, 0.4 * s, zero],
            [c, -0.4 * s, zero],
            [0.4 * c, s, zero],
            [c, c, zero],
        ]
    ).transpose(2, 0, 1)
    vel = np.array(
        [
            [zero, -s, c],
            [-s, c, zero],
            [-s, -0.122 / 0.08 * e, zero],
            [-s, 0.4 * c, zero],
            [-s, -0.4 * c, zero],
            [-0.4 * s, c, zero],
            [-s, -s, zero],
        ]
    ).transpose(2, 0, 1) * (0.08 / RATE)
    phase = 0.23
    angle = phase + pattern_speed * RATE * t
    r = np.zeros((len(t), 3, 3))
    r[:, 0, 0] = r[:, 1, 1] = np.cos(angle)
    r[:, 0, 1] = -np.sin(angle)
    r[:, 1, 0] = np.sin(angle)
    r[:, 2, 2] = 1
    inertial = np.einsum("tij,tnj->tni", r, data)
    inertial_v = np.einsum("tij,tnj->tni", r, vel + np.cross([0, 0, pattern_speed], data))
    return {"position": inertial, "velocity": inertial_v, "time": t, "pattern_speed": pattern_speed, "phase": phase}


def test_classification_requires_corotation_for_bar_and_separates_circulation():
    track = sample()
    result = frequency_map(track, classify=True)
    assert result.frame == "rotating"
    assert float(result.pattern_speed) == 35.0
    assert float(result.phase) == 0.23
    assert list(result.family) == ["tube", "tube", "box", "x1-related", "tube", "tube", "unclassified"]
    assert result.circulation_axis[:2].tolist() == ["x", "z"]
    np.testing.assert_allclose(result.circulation[3:5, 2], [1.0, -1.0], atol=1e-10)
    np.testing.assert_allclose(result.axis_ratio[3:6], 0.4, atol=0.01)
    np.testing.assert_allclose(result.omega_R[3] / result.omega_phi[3], 2.0, rtol=1e-5)
    assert result.omega_phi[4] < 0
    inertial = frequency_map(track, frame="inertial", classify=True)
    assert "x1-related" not in inertial.family
    assert "x1-related" not in frequency_map(sample(0.0), classify=True).family
    backwards = frequency_map(sample(-35.0), classify=True)
    assert backwards.family[4] == "x1-related"
    assert backwards.family[3] == "tube"


def test_missing_velocities_or_ambiguous_options_cannot_produce_labels():
    track = sample()
    del track["velocity"]
    with pytest.raises(ValueError, match="velocity"):
        frequency_map(track, classify=True)
    with pytest.raises(ValueError, match="classify"):
        frequency_map(track, classify=1)
    with pytest.raises(ValueError, match="frame"):
        frequency_map(track, frame="disk")


def test_measured_bar_angle_rotates_only_diagnostic_axes():
    data = OrbitTrack(sample())
    original = data["position"].copy()
    angle = SimArray(90.0, "deg")
    unaligned = data.frequency_map(classify=True)
    source = OrbitIntegration([1, 0, 0], [0, 20, 0], dt=1, steps=4095, source=PotentialExpansion())
    aligned = OrbitFrequencies(source=source, bar_angle=angle, classify=True).process(data)
    np.testing.assert_array_equal(aligned.family, data.frequency_map(bar_angle=angle, classify=True).family)
    assert float(aligned.bar_angle) == pytest.approx(np.pi / 2)
    assert float(aligned.phase) == 0.23
    assert unaligned.family[3] == "x1-related" and unaligned.family[5] == "tube"
    assert aligned.family[5] == "x1-related" and aligned.family[3] == "tube"
    # A degree in the unit table is rounded to 0.01745329251 rad.
    # Verify that conversion and the exact quarter-turn independently.
    assert float(aligned.bar_angle) == float(angle.in_units("rad"))
    q, v = data.in_frame(bar_angle=np.pi / 2)
    q0, v0 = data.in_frame()
    for transformed, reference in [(q, q0), (v, v0)]:
        np.testing.assert_allclose(transformed, np.asarray(reference)[..., [1, 0, 2]] * [1, -1, 1], atol=1.0e-11)
    c, s = np.cos(float(angle.in_units("rad"))), np.sin(float(angle.in_units("rad")))
    matrix = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    for transformed, reference in zip(data.in_frame(bar_angle=angle), (q0, v0), strict=True):
        np.testing.assert_allclose(transformed, np.asarray(reference) @ matrix.T, atol=1.0e-11)
    np.testing.assert_array_equal(data["position"], original)
    with pytest.raises(ValueError, match="bar_angle"):
        data.frequency_map(frame="inertial", bar_angle=angle)
    with pytest.raises(ValueError, match="bar_angle"):
        data.in_frame("inertial", bar_angle=angle)


def test_large_conservation_errors_suppress_labels_without_losing_usable_lines():
    track = sample()
    track["max_relative_error"] = np.array([0.1, 1e-6, 0.0, np.nan, 0.0, 0.0, 0.0])
    result = frequency_map(track, classify=True)
    assert list(result.family[:4]) == ["unclassified", "tube", "box", "unclassified"]
    assert result.conservation_ok[:4].tolist() == [False, True, True, False]
    assert np.isfinite(result.omega[0, 1])
    assert frequency_map(track, classify=True, max_drift=0.2).family[0] == "tube"


def test_reciprocal_line_exchange_with_small_fractional_drift_withholds_family():
    t = np.arange(8192)
    a, b = 2 * np.pi * np.array([128, 132]) / 4096
    first = np.where(t < 4096, 1.0, 0.35) * np.exp(1j * a * t)
    second = np.where(t < 4096, 0.35, 1.0) * np.exp(1j * b * t)

    def xy(z):
        return np.column_stack((z.real, z.imag, np.zeros_like(t)))

    track = {"time": t, "position": xy(first + second), "velocity": xy(1j * (a * first + b * second) / RATE)}
    result = frequency_map(track, classify=True, n_terms=2)
    assert result.possible_line_switch.tolist() == [[True, True, False]]
    assert result.diffusion[0] == pytest.approx(4 / 128)
    assert result.circulation[0, 2] > 0.95
    assert result.family.tolist() == ["unclassified"]
    assert result.circulation_axis.tolist() == [""]
