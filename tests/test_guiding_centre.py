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


def test_exactly_symmetric_rings_use_one_sample_and_reproduce_full_quadrature(monkeypatch):
    import pynbodyext.kernels.circularity as circles

    calls = []
    original = circles.sample_curve

    def record(evaluate, axis, radii, nphi, limits):
        calls.append(nphi)
        return original(evaluate, axis, radii, nphi, limits)

    monkeypatch.setattr(circles, "sample_curve", record)
    model = isochrone_potential(1e11, 3, vertical_scale=1)
    q = [[1.5, 0, 0], [2, 0, 0.3], [1, 0, 0]]
    u = [[-3, 0.01, 0.1], [1, -45, 6], [9, 0, 0]]
    results = [guiding_centre(pot, q, u) for pot in (model, _shell(2))]
    guiding_centre(model, q, u, axis=[0, 0.1, 1], allow_average=True, nphi=32)
    guiding_centre(model, q, u, axis=[0, 1e-14, 1], nphi=48)
    lopsided = fit_potential([[1, 1, 0]], [1e8], nmax=1, lmax=2)
    guiding_centre(model + lopsided, q, u, allow_average=True, nphi=24)
    assert calls == [1, 1, 32, 48, 24]

    def full(evaluate, axis, radii, nphi, limits):
        return original(evaluate, axis, radii, 64, limits)

    monkeypatch.setattr(circles, "sample_curve", full)
    for pot, fast in zip((model, _shell(2)), results, strict=True):
        ref = guiding_centre(pot, q, u)
        for key in ("valid", "local_valid", "circularity_valid", "hits", "energy_hits", "reason"):
            np.testing.assert_array_equal(fast[key], ref[key])
        for key in ("guiding_radius", "jc", "epsilon", "epsilon_local", "kappa", "omega"):
            np.testing.assert_allclose(fast[key], ref[key], rtol=1e-7, atol=1e-9, equal_nan=True)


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


def _shell(order):
    # The finite radial expansion can change sign inside the mass shell.
    return fit_potential([[1.0, 0.0, 0.0]], [1e10], nmax=order, lmax=0, scale_radius=1.0)


def test_small_momenta_at_the_inner_edge_are_resolved_on_either_grid():
    model = _shell(2)
    field = model.compile()
    speeds = np.array([0.001, -0.01, 0.1, -0.5, 1.0, -3.0])
    x = np.tile([1.5, 0, 0], (len(speeds), 1))
    v = np.outer(speeds, [0.0, 1.0, 0.0])

    def squared_momentum(r):
        force = np.asarray(field(np.outer(r, [1.0, 0.0, 0.0]))[1])
        return -force[:, 0] * r**3

    # Solve the signed force equation even on the outward side of the bracket.
    lo, hi = np.full_like(speeds, 0.3), np.full_like(speeds, 0.5)
    assert np.all(squared_momentum(lo) < 0)
    for _ in range(55):
        mid = (lo + hi) / 2
        left = squared_momentum(mid) < (1.5 * speeds) ** 2
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    step = mid * 1e-5
    kappa = np.sqrt((squared_momentum(mid + step) - squared_momentum(mid - step)) / (2 * step * mid**3))
    for radii in (None, np.geomspace(0.01, 4.0, 97)):
        g = guiding_centre(model, x, v, radii=radii)
        assert g.valid.all()
        np.testing.assert_array_equal(g.hits, 1)
        assert g.lz.units == g.momentum_floor.units
        assert (np.abs(np.asarray(g.lz)) > np.asarray(g.momentum_floor)).all()
        np.testing.assert_allclose(g.guiding_radius, mid, rtol=2e-6)
        np.testing.assert_allclose(g.kappa, kappa, rtol=0.005)
        np.testing.assert_array_equal(np.sign(g.omega), np.sign(speeds))


def test_force_reversals_cannot_hide_the_other_two_roots():
    model = _shell(4)
    p = [1.5, 0, 0]
    v = [0, 0.01, 0]
    for radii, count in [(None, 3), (np.geomspace(1.0e-4, 4.0, 97), 3), (np.geomspace(0.01, 4.0, 97), 2)]:
        # The innermost root is below 0.001 kpc and can lie outside the requested range.
        g = guiding_centre(model, p, v, radii=radii)
        assert not g.valid[0] and np.isnan(g.guiding_radius[0])
        assert g.hits[0] == count and g.reasons[g.reason[0]] == "ambiguous_orbit"


def test_unresolved_edge_momentum_cannot_leak_into_a_single_central_solution():
    g = guiding_centre(_shell(4), [1.5, 0, 0], [0, 1e-8, 0])
    assert g.low_momentum[0] and not g.valid[0]
    assert 0 < abs(g.lz[0]) <= g.momentum_floor[0]
    assert np.isnan(g.guiding_radius[0])


def test_force_edge_refinement_keeps_supplied_knots_and_reuses_the_stellar_curve():
    r = np.geomspace(0.01, 4, 97)
    s = tracers([1.0, 1.0], [1.5, 1.5])
    s["vel"][:] = [[0, 0.01, 0], [0, -0.01, 0]]
    field = _shell(2)
    stars = StellarKinematics(field, radii=r, axis=(0, 0, 1))(s)
    sampled = np.asarray(stars.curve["radius"])
    assert len(sampled) > len(r) and np.all(np.diff(sampled) > 0)
    np.testing.assert_array_equal(sampled[np.searchsorted(sampled, r)], r)
    assert sampled[0] == r[0] and sampled[-1] == r[-1]
    original = guiding_centre(stars)
    fresh = guiding_centre(field, s, radii=r)
    assert original.valid.all()
    np.testing.assert_allclose(original.guiding_radius, fresh.guiding_radius)
    np.testing.assert_allclose(original.epsilon, stars.epsilon)
    np.testing.assert_allclose(original.epsilon_local, stars.epsilon_local)
    # A measured gap represents unavailable data and cannot be resampled.
    g = guiding_centre({"radius": r, "v_circ": np.where(r < 0.37, np.nan, 100.0)}, s)
    assert not g.valid.any() and not g.energy_known
