"""Convergence and honest sampling failures of generating functions on stored tracks."""

import numpy as np
import pytest

from pynbodyext.analysis.action_fit import fit_orbit_actions
from pynbodyext.analysis.actions import orbital_actions
from pynbodyext.analysis.orbits import integrate_orbit
from pynbodyext.analysis.potential import isochrone_potential
from pynbodyext.calculate import ValueCodec


@pytest.mark.parametrize("dt", [1, -1])
def test_nontrivial_fourier_fit_and_spectral_check_in_both_time_directions(dt):
    model = isochrone_potential(1e11, 2, vertical_scale=1)
    p = [[5, 0, 1], [6, 0, -1]]
    v = [[30, 115, 40], [22, -136, 21]]
    exact = orbital_actions(model, p, v)
    track = model.integrate(p, v, dt=dt, steps=4096, method="yoshida4")
    low = fit_orbit_actions(track, max_order=2)
    high = fit_orbit_actions(track, max_order=6, spectrum=True)
    assert high.valid.all() and not low.valid.any()
    assert np.all(high.action_rms < low.action_rms)
    assert np.all(high.angle_rms < low.angle_rms)
    np.testing.assert_allclose(high.actions, exact.actions, atol=0.04)
    np.testing.assert_allclose(high.frequencies, exact.frequencies, rtol=3e-5)
    np.testing.assert_allclose(high.frequencies[:, 0], high.spectrum.omega_R, rtol=2e-5)
    np.testing.assert_allclose(high.frequencies[:, 1], high.spectrum.omega_phi, rtol=2e-5)
    np.testing.assert_allclose(high.frequencies[:, 2], high.spectrum.omega[:, 2], rtol=2e-5)
    assert np.max(np.abs(high.coefficients)) > 0
    codec = ValueCodec(portable_only=True)
    loaded = codec.decode(codec.encode(high))
    np.testing.assert_array_equal(loaded.angles, high.angles)
    assert np.all(high.condition < 1e8)


def test_spherical_toy_recovers_the_same_torus_and_checks_cadence():
    model = isochrone_potential(1e11, 2)
    p, v = [5, 0, 1], [30, 115, 40]
    track = model.integrate(p, v, dt=0.5, steps=4096, method="yoshida4")
    exact = orbital_actions(model, p, v)
    fit = fit_orbit_actions(track, toy=model)
    assert fit.valid[0] and fit.toy_frequencies is None
    np.testing.assert_allclose(fit.actions, exact.actions, rtol=2e-6)
    np.testing.assert_allclose(fit.frequencies, exact.frequencies, rtol=2e-6)
    np.testing.assert_allclose(fit.angles, exact.angles, atol=1e-5)
    coarse = model.integrate(p, v, dt=0.5, steps=4096, stride=32, method="yoshida4")
    fail = fit_orbit_actions(coarse, toy=model)
    assert fail.reasons[fail.reason[0]] == "undersampled" and np.isnan(fail.actions).all()
    track["energy"][10, 0] += 2000
    assert fit_orbit_actions(track).reason[0] == 1


def test_resonance_and_missing_modes_are_not_proof_of_conservation():
    def field(p):
        return 0.5 * (p * p).sum(axis=1), -p

    t = integrate_orbit(field, [1, 0, 1], [0, 0.5, 1], dt=20, steps=2048, method="yoshida4")
    a = fit_orbit_actions(t)
    assert a.energy_drift[0] < 1e-6 and a.reasons[a.reason[0]] == "incomplete_coverage"
    assert a.cycles.min() < 0.05
    with pytest.raises(ValueError, match="static"):
        fit_orbit_actions(integrate_orbit(field, [1, 0, 1], [0, 0.5, 1], dt=1, steps=50, pattern_speed=1))
    with pytest.raises(ValueError, match="order"):
        fit_orbit_actions(t, max_order=1)
    t["time"][1] += 1
    with pytest.raises(ValueError, match="uniform"):
        fit_orbit_actions(t)


def test_confocal_toy_is_exact_and_mismatched_flattened_fields_are_not_toys():
    from pynbodyext.properties import FitOrbitActions, OrbitIntegration, PotentialExpansion

    a = isochrone_potential(1e11, 3, vertical_scale=1.0)
    b = isochrone_potential(1e10, 3.5, vertical_scale=np.sqrt(3.5**2 - 8))
    m = a + b
    p, v = [5.0, 0.0, 1.0], [30.0, 115.0, 40.0]
    track = m.integrate(p, v, dt=2.0, steps=1024, method="dop853", rtol=1e-11)
    fit = fit_orbit_actions(track, toy=m)
    exact = orbital_actions(m, p, v)
    assert fit.valid[0] and not exact.approximate
    np.testing.assert_allclose(fit.actions, exact.actions, rtol=1e-7)
    np.testing.assert_allclose(fit.frequencies, exact.frequencies, rtol=1e-7)
    incompatible = a + isochrone_potential(1e10, 2.0, vertical_scale=1.0)
    with pytest.raises(ValueError, match="separable"):
        fit_orbit_actions(track, toy=incompatible)
    with pytest.raises(ValueError, match="separable"):
        FitOrbitActions(source=OrbitIntegration(p, v, dt=1, steps=64, source=PotentialExpansion()), toy=incompatible)
