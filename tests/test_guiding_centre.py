"""Stable angular-momentum roots, deliberately missing energies and rotating frames."""

import numpy as np
import pytest
from pynbody.array import SimArray
from stellar_helpers import GM, field, tracers

from pynbodyext.analysis.guiding import guiding_centre
from pynbodyext.analysis.potential import fit_potential, isochrone_potential
from pynbodyext.extensions.properties.stellar import StellarKinematics


def test_angular_momentum_vs_energy_and_local_proxy():
    sim = tracers([1, -1, 0.7, 0.7, 0, 1], [3, 3, 3, 3, 3, 3])
    sim["vel"][3] *= 0.7
    sim["vel"][-1] *= 3
    stars = StellarKinematics(field(), axis=(0, 0, 1))(sim)
    g = guiding_centre(stars)
    np.testing.assert_array_equal(g.ids, stars.ids)
    np.testing.assert_array_equal(g.valid, [True, True, True, True, False, False])
    np.testing.assert_allclose(g.epsilon, stars.epsilon, equal_nan=True)
    np.testing.assert_allclose(g.epsilon_local, stars.epsilon_local)
    np.testing.assert_allclose(g.guiding_radius[:2], 3, rtol=1e-6)
    np.testing.assert_allclose(g.epsilon_local[:4], [1, -1, 0.7, 0.49], rtol=1e-6)
    assert g.epsilon[3] > g.epsilon_local[3]
    assert g.guiding_radius[2] < g.circular_radius[2]
    assert g.epicycle_amplitude[2] > abs(g.offset[2])
    assert g.reasons[g.reason[4]] == "low_momentum"
    assert g.reasons[g.reason[5]] == "unbound"
    assert np.isnan(g.guiding_radius[4:]).all()
    r = np.asarray(g.guiding_radius[:4])
    np.testing.assert_allclose(r * np.sqrt(GM * r) / (r + 2), np.abs(g.lz[:4]), rtol=2e-6)


def test_flat_curve_mixed_units_gaps_and_retrograde_motion():
    curve = {
        "radius": SimArray(1000 * np.arange(1, 7.0), "pc"),
        "v_circ": SimArray([2e5, 2e5, 2e5, np.nan, 2e5, 2e5], "m s^-1"),
    }
    v = np.array([250, -250, 400, 20, 510, 1e-13])
    g = guiding_centre(
        curve, np.tile([2, 0, 0], (6, 1)), np.column_stack((np.full(6, 7), v, 0 * v)), min_lz="1e-10 kpc km s^-1"
    )
    np.testing.assert_allclose(g.guiding_radius, [2.5, 2.5, np.nan, np.nan, 5.1, np.nan], equal_nan=True)
    assert g.retrograde.sum() == 1 and g.epsilon_local[1] == pytest.approx(-1.25)
    assert np.isnan(g.epsilon).all() and not g.energy_known
    assert g.low_momentum[-1]
    assert g.epicycle_amplitude[0] == pytest.approx(np.hypot(0.5, 7 / g.kappa[0]))
    binned = {
        "radius": [1, 2, 4, 5],
        "v_circ": [1, 1, 1, 1],
        "r_min": [0.5, 1.5, 3.5, 4.5],
        "r_max": [1.5, 2.5, 4.5, 5.5],
    }
    gap = guiding_centre(binned, [3, 0, 0], [0, 1, 0])
    assert not gap.valid[0] and np.isnan(gap.epsilon_local[0])


@pytest.mark.parametrize(
    "jc,reason",
    [
        ([1, 4, 2, 6, 9], "ambiguous_orbit"),
        ([5, 4, 3, 2, 1], "unstable"),
        ([1, 3, 3, 5, 7], "ambiguous_orbit"),
        ([3, 3, 3, 3, 3], "unstable"),
        ([0, 0, 0, 0, 0], "outside_curve"),
    ],
)
def test_nonunique_and_nonstable_roots(jc, reason):
    r = np.arange(1.0, 6)
    g = guiding_centre({"radius": r, "v_circ": jc / r}, [1, 0, 0], [0, 3, 0])
    assert g.reasons[g.reason[0]] == reason and np.isnan(g.guiding_radius[0])


def test_signed_pole_asymmetry_and_weak_axis_do_not_become_components():
    model = isochrone_potential(1e11, 2)
    q = [3, 0, 0]
    v = [0, 0, -100]
    g = guiding_centre(model, q, v, axis=[0, 4, 0])
    assert g.lz[0] == 300 and g.valid[0]
    assert guiding_centre(model, q, v).low_momentum[0]
    off = fit_potential([[1, 0, 0], [1, 1, 0]], [1e8] * 2, nmax=1, lmax=2) + model
    rejected = guiding_centre(off, q, [0, 100, 0])
    assert not rejected.valid.any() and np.isnan(rejected.epsilon).all()
    assert not rejected.local_valid.any() and np.isnan(rejected.epsilon_local).all()
    approx = guiding_centre(off, q, [0, 100, 0], allow_average=True)
    assert approx.valid[0] and approx.averaged
    stars = StellarKinematics(model)(tracers([1, -1]))
    weak = guiding_centre(stars)
    assert weak.reasons[weak.reason[0]] == "weak_spin" and np.isnan(weak.lz).all()
    assert guiding_centre(stars, axis=[0, 0, 1]).valid.all()
    with pytest.raises(ValueError, match="nphi"):
        guiding_centre(off, q, v, nphi=4)


def test_empty_and_malformed():
    assert guiding_centre(field(), np.empty((0, 3)), np.empty((0, 3))).valid.size == 0
    for r, v in [([1], [1]), ([2, 1], [1, 2]), ([1, 2], [1, -2]), ([1, 2], [np.inf, 2]), ([1, 2], np.ma.masked_all(2))]:
        with pytest.raises(ValueError):
            guiding_centre({"radius": r, "v_circ": v}, [1, 0, 0], [0, 1, 0])


def test_singular_tracer_never_contaminates_neighbours_or_branch_masks():
    m = isochrone_potential(1e11, 0)
    s = tracers([1, -1, 1])
    s["pos"][0] = 0
    f = StellarKinematics(m, axis=[0, 0, 1])(s)
    assert f.valid.tolist() == [False, True, True]
    for g in (guiding_centre(f), guiding_centre(m, s)):
        assert g.valid.tolist() == [False, True, True]
        assert g.reasons[g.reason[0]] == "outside_field"
        np.testing.assert_array_equal(g.energy_hits, [0, 1, 1])
        np.testing.assert_array_equal(g.circularity_valid, g.valid)
        np.testing.assert_array_equal(g.local_valid, g.valid)
        np.testing.assert_allclose(np.asarray(g.omega[1:]), np.asarray(g.kappa[1:]) * [-1, 1], rtol=2e-6)
        np.testing.assert_allclose(g.epicycle_fraction[1:], g.epicycle_amplitude[1:] / g.guiding_radius[1:])


def test_resolved_momentum_root_survives_unresolved_circular_energy_in_a_finite_core():
    model = isochrone_potential(1e11, 3)
    r = np.geomspace(3e-11, 3e-7, 5)
    omega = np.sqrt(model.gravity * 1e11 / 108)
    g = guiding_centre(model, np.outer(r, [1, 0, 0]), np.outer(r * omega, [0.5, -0.8, 0.3]))
    assert g.valid.all() and g.local_valid.all() and not g.circularity_valid.any()
    np.testing.assert_allclose(g.guiding_radius, np.sqrt(0.8) * r, rtol=2e-6, atol=0)
    np.testing.assert_allclose(g.epsilon_local, -0.8, rtol=2e-6)
    np.testing.assert_allclose(g.kappa, 2 * omega, rtol=2e-6)
    assert np.isnan(g.epsilon).all()
