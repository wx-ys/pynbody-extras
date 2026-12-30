"""Separate time stepping, potential mismatch, line estimation and detuning."""

import numpy as np
import pytest

from pynbodyext.kernels.orbit_units import KPC_PER_MYR
from pynbodyext.properties import frequency_map, integrate_orbit


def oscillator(omega):
    def field(points):
        return 0.5 * omega**2 * np.sum(points**2, axis=-1), -(omega**2) * points

    return field


@pytest.mark.parametrize("periods", [5, 20, 50])
def test_nearly_identical_forces_and_conserved_energy_do_not_bound_phase(periods):
    fields = [oscillator(w) for w in (1.0, 1.01)]
    start = np.array([1.0, 0.0, 0.0])
    stop = 2 * np.pi * periods
    assert abs(fields[1](start)[1][0] / fields[0](start)[1][0] - 1) == pytest.approx(0.0201)
    phases = []
    for omega, field in zip((1.0, 1.01), fields, strict=True):
        results = []
        for samples in (32, 64):
            delta = 2 * np.pi / samples
            tr = integrate_orbit(
                field, start, [0.0, 0.0, 0.0], dt=delta / KPC_PER_MYR, steps=periods * samples, method="leapfrog"
            )
            x = tr.position[-1, 0, 0]
            v = tr.velocity[-1, 0, 0]
            results.append(np.hypot(x - np.cos(omega * stop), v / omega + np.sin(omega * stop)))
            # Störmer-Verlet dispersion, measured independently of the continuous oscillator.
            expected = 2 * np.arcsin(0.5 * omega * delta) / delta
            measured = float(tr.frequency_map(min_cycles=1.0).omega[0, 0])
            assert abs(measured - expected) < 3e-5
        assert 3.6 < results[0] / results[1] < 4.2
        accurate = integrate_orbit(
            field,
            start,
            [0.0, 0.0, 0.0],
            dt=2 * np.pi / (32 * KPC_PER_MYR),
            steps=periods * 32,
            method="dop853",
            rtol=1.0e-11,
            atol=1.0e-13,
        )
        assert accurate.max_relative_error[0] < 1.0e-8
        z = np.asarray(accurate.position[:, 0, 0]) - 1j * np.asarray(accurate.velocity[:, 0, 0]) / omega
        phases.append(np.unwrap(np.angle(z))[-1])
        assert phases[-1] == pytest.approx(omega * stop, abs=2.0e-8)
        assert abs(float(accurate.frequency_map(min_cycles=1.0).omega[0, 0]) - omega) < 3e-5
    assert phases[1] - phases[0] == pytest.approx(0.01 * stop, abs=2.0e-8)
    if periods == 50:
        assert np.cos(phases[0]) - np.cos(phases[1]) == pytest.approx(2.0)


def test_relation_bounds_use_repeats_and_two_disjoint_windows():
    def lines(speed):
        t = np.arange(1024)
        q = np.column_stack((np.cos(0.224 * t), np.sin(0.112 * speed * t), np.zeros_like(t)))
        return frequency_map({"time": t, "position": q})

    a, b, c = lines(1), lines(1.001), lines(1.03)
    stable = a.relation_stability((1, -2, 0), b, tolerance=0.002)
    assert stable["stable"].tolist() == [True]
    assert stable["detuning"].shape == (2, 3, 1)
    assert stable["signed_detuning"][1, 0, 0] == pytest.approx(-0.001 / 2.001, abs=2e-6)
    np.testing.assert_array_equal(abs(stable["signed_detuning"]), stable["detuning"])
    assert stable["max_detuning"][0] == pytest.approx(0.001 / 2.001, abs=2e-6)
    changed = a.relation_stability((1, -2, 0), b, c, tolerance=0.002)
    assert changed["stable"].tolist() == [False]
    assert changed["max_detuning"][0] == pytest.approx(0.03 / 2.03, abs=2.0e-6)
    assert not a.relation_stability((1, 0, -1))["resolved"][0]
    b.possible_line_switch[0, 1] = True
    assert not a.relation_stability((1, -2, 0), b)["stable"][0]
    with pytest.raises(ValueError):
        a.relation_stability((0, 0, 0))
    with pytest.raises(ValueError):
        a.relation_stability((1.5, -2, 0))


def test_spatial_coverage_is_a_per_orbit_guard_for_detuning_and_labels():
    starts = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    velocities = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    tr = integrate_orbit(oscillator(1.0), starts, velocities, dt=0.08 / KPC_PER_MYR, steps=2048)
    tr["potential_quality"] = {"passed": True}
    tr["in_sample_bounds"] = np.array([True, False])
    lines = tr.frequency_map(classify=True)
    assert np.isfinite(lines.omega[:, :2]).all()
    assert lines.family[0] != "unclassified" and lines.family[1] == "unclassified"
    flags = lines.relation_stability((1, -1, 0))
    assert flags["resolved"].all()
    assert flags["quality_ok"].tolist() == [True, False]
    assert flags["stable"].tolist() == [True, False]
    rotated = tr.frequency_map()
    lines.potential_quality["frame"] = "disc"
    rotated.potential_quality["frame"] = "halo"
    with pytest.raises(ValueError, match="frame"):
        lines.relation_stability((1, -1, 0), rotated)
