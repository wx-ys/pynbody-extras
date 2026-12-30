"""Independent analytic, orbit-integration and quadrature comparisons."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from stellar_helpers import field, tracers

from pynbodyext.analysis.actions import orbital_actions
from pynbodyext.analysis.orbits import integrate_orbit
from pynbodyext.analysis.potential import PotentialModel, fit_cylindrical_potential, fit_potential, isochrone_potential
from pynbodyext.calculate import ValueCodec
from pynbodyext.extensions.properties.stellar import StellarKinematics
from pynbodyext.kernels.orbit_units import KPC_PER_MYR


def phase_error(a, b):
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b)))))


@pytest.mark.parametrize("scale", [0.0, 1.0, 3.0])
def test_independent_spherical_integrals_at_peri_and_almost_at_apo(scale):
    rng = np.random.default_rng(43)
    m = isochrone_potential(1e11, scale)
    p = 5 * rng.normal(size=(257, 3))
    escape = np.sqrt(-2 * np.asarray(m.potential(p)))
    v = rng.normal(size=p.shape)
    v *= (escape * np.geomspace(0.001, 0.999, len(v)) / np.linalg.norm(v, axis=1))[:, None]
    a = orbital_actions(m, p, v)
    q = orbital_actions(m, p, v, method="spherical")
    assert q.valid.all() and a.valid.all() and q.angle_valid.all()
    assert (a.eccentricity > 0.999).any() and a.low_momentum.any()
    np.testing.assert_allclose(q.radial_bounds, a.radial_bounds, rtol=2e-10)
    np.testing.assert_allclose(q.actions, a.actions, rtol=1e-9)
    np.testing.assert_allclose(q.frequencies, a.frequencies, rtol=1e-8)
    assert phase_error(q.angles, a.angles).max() < 2e-7
    p0 = np.asarray(a.radial_bounds[:8, 0])
    j = np.linalg.norm(np.cross(p[:8], v[:8]), axis=1)
    peri = orbital_actions(m, np.outer(p0, [1, 0, 0]), np.outer(j / p0, [0, 1, 0]), method="spherical")
    assert peri.valid.all()
    np.testing.assert_allclose(peri.jr, a.jr[:8], rtol=2e-8)
    np.testing.assert_allclose(phase_error(peri.angles[:, 0], 0), 0, atol=1e-8)


@pytest.mark.parametrize("b,method", [(3, "auto"), (3, "spherical"), (1, "auto"), (0.25, "auto")])
def test_canonical_rates_include_azimuthal_sign_and_vertical_quadrants(b, method):
    m = isochrone_potential(1e11, 3, vertical_scale=b)
    p = np.array([[6, 0, -1.5], [4, 2, 5], [2, -3, 0.1], [3, 2, -3]], float)
    v = np.array([[20, -130, 27], [45, 88, -10], [110, 25, 7], [-72, 140, -77]], float)
    tr = m.integrate(p, v, method="dop853", dt=2, steps=450, stride=5, rtol=2e-12, atol=1e-13)
    sol = orbital_actions(m, tr.position.reshape(-1, 3), tr.velocity.reshape(-1, 3), method=method)
    assert sol.valid.all() and sol.frequency_valid.all() and sol.angle_valid.all()
    assert not sol.approximate
    actions, angles, freq = (
        np.asarray(a).reshape(tr.position.shape) for a in (sol.actions, sol.angles, sol.frequencies)
    )
    np.testing.assert_allclose(actions / actions[:1], 1, atol=1e-8)
    np.testing.assert_allclose(freq / freq[:1], 1, atol=2e-7)
    expected = angles[0] + freq[0] * np.asarray(tr.time)[:, None, None] * KPC_PER_MYR
    assert phase_error(angles, expected).max() < 5e-7
    assert np.all(np.sign(freq[:, :, 1]) == np.sign(actions[:, :, 1]))
    assert sol.actions.units == units.Unit("kpc km s^-1")
    assert sol.angles.units == units.Unit("rad")
    assert sol.frequencies.units == units.Unit("km s^-1 kpc^-1")


def test_polar_circular_radial_retrograde_unbound_and_singular_limits():
    m = isochrone_potential(1e11, 3)
    vc = np.sqrt(-8 * m.acceleration([8, 0, 0])[0])
    p = np.tile([8, 0, 0], (6, 1))
    p[-1] = 0
    v = [[0, -vc, 0], [0, 0, 90], [10, 0, 0], [20, 1e-3, 0], [20, 1000, 0], [0, 2, 0]]
    for method in ("isochrone", "spherical"):
        a = orbital_actions(m, p, v, method=method)
        assert a.valid.tolist() == [True] * 4 + [False, False]
        assert a.jr[0] == a.jz[0] == 0 and a.jphi[0] < 0
        assert a.angle_valid[0].tolist() == [False, True, False]
        assert a.jz[1] == 720 and a.jphi[1] == 0 and not a.frequency_valid[1, 1]
        assert a.angle_valid[2].tolist() == [True, False, False]
        assert a.jphi[3] > 0 and a.low_momentum[3]
        assert a.reasons[a.reason[4]] == "unbound" and a.jphi[4] == 8000
        assert a.reasons[a.reason[5]] == "singular_chart"
        assert np.isnan(a.actions[~a.valid, 0]).all()


def oscillator(p):
    gradient = p * np.array([4.0, 4.0, 9.0])
    return 0.5 * np.sum(p * gradient, axis=1), -gradient


def test_separable_external_cylinder_uses_no_escape_zero():
    q, v = np.array([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0]]), np.array([[4.0, 5.0, 6.0], [0.0, -2.0, 0.0]])
    fit = orbital_actions(oscillator, q, v, method="cylindrical")
    assert fit.valid.all() and not fit.approximate
    np.testing.assert_allclose(fit.actions, [[6.125, -3, 19.5], [0, -2, 0]], atol=1e-9)
    np.testing.assert_allclose(fit.frequencies, [[4, -2, 3]] * 2, rtol=1e-6)
    a = orbital_actions(oscillator, q, v, method="adiabatic")
    np.testing.assert_allclose(a.actions, fit.actions)
    assert a.approximate and not a.angle_valid.any() and not a.frequency_valid.any()
    tr = integrate_orbit(oscillator, q, v, method="dop853", dt=5, steps=200)
    end = orbital_actions(oscillator, tr.position[-1], tr.velocity[-1], method="cylindrical")
    assert (
        phase_error(
            end.angles[0], np.asarray(fit.angles[0]) + np.asarray(fit.frequencies[0]) * 1000 * KPC_PER_MYR
        ).max()
        < 1e-7
    )
    with pytest.raises(ValueError, match="symmetry"):
        orbital_actions(oscillator, q, v, method="spherical")


def test_exact_cylinder_at_vanishing_spin_preserves_both_oscillations():
    r = np.array([1.0, 2.0, 1.0, 1.0, 1.0])
    q = np.column_stack((r, 0 * r, 0.5 * r))
    v = np.column_stack(([3.0, 0.0, -3.0, 3.0, 3.0], [0.0, 0.0, 0.0, -1e-8, 1e-8], 2 * r))
    a = orbital_actions(oscillator, q, v, method="cylindrical", order=128)
    assert a.valid.all() and a.low_momentum.all()
    np.testing.assert_allclose(a.jr, (v[:, 0] ** 2 + (2 * r - np.abs(v[:, 1])) ** 2) / 8, rtol=1e-11)
    np.testing.assert_allclose(a.jz, (v[:, 2] ** 2 + 9 * q[:, 2] ** 2) / 6, rtol=1e-11)
    np.testing.assert_allclose(a.radial_bounds[:3, 0], 0)
    np.testing.assert_allclose(a.frequencies[:, 0], 4.0, rtol=1e-8)
    np.testing.assert_allclose(a.frequencies[:, 2], 3.0, rtol=1e-8)
    np.testing.assert_allclose(a.frequencies[3:, 1], [-2.0, 2.0], rtol=1e-8)
    assert not a.frequency_valid[:3, 1].any() and not a.angle_valid[:3, 1].any()
    expected = (2 * np.arctan2(2 * r[:3], v[:3, 0])) % (2 * np.pi)
    np.testing.assert_allclose(a.angles[:3, 0], expected, atol=1e-8)
    np.testing.assert_allclose(a.angles[:, 2], np.arctan2(3 * q[:, 2], v[:, 2]), atol=1e-8)


def test_separable_cylinder_does_not_reflect_at_a_central_separatrix():
    def barrier(p):
        x, y, z = p.T
        u = x**2 + y**2 - 1
        return 0.5 * (u**2 + z**2), -np.column_stack((2 * x * u, 2 * y * u, z))

    q = np.tile([1.0, 0, 0.2], (3, 1))
    v = np.array([[1.0, 0, 0.0], [2.0, 0, 0.0], [0.0, 0.1, 0.2]])
    a = orbital_actions(barrier, q, v, method="cylindrical")
    assert a.valid.tolist() == [False, True, True]
    assert np.isnan(a.jr[0]) and not a.frequency_valid[0].any()
    assert a.radial_bounds[1, 0] == 0


def test_undefined_cylinder_axis_does_not_discard_the_regular_tubes():
    def annulus(p):
        if (np.hypot(p[:, 0], p[:, 1]) == 0).any():
            raise ValueError("Outside the measured annulus.")
        return oscillator(p)

    q = np.tile([1.0, 0.0, 0.5], (3, 1))
    v = [[1, 0, 2], [1, 1e-15, 2], [1, 1, 2]]
    a = orbital_actions(annulus, q, v, method="cylindrical")
    assert a.valid.tolist() == [False, False, True]
    assert np.isnan(a.jr[:2]).all() and a.jphi[1] > 0
    np.testing.assert_allclose(a.actions[2], [0.25, 1.0, 6.25 / 6])


def test_exact_prolate_focal_recovery_and_incompatible_cylindrical_claim():
    m = isochrone_potential(1e11, 4, vertical_scale=1)
    p, v = [[6, 1, 0], [4, 3, 2], [4, 0, 0]], [[10, -150, 30], [35, 120, 23], [10, 0, 100]]
    ref = orbital_actions(m, p, v)
    local = orbital_actions(m.compile(), p, v, method="staeckel")
    assert not ref.approximate and local.approximate
    assert not local.valid[2] and local.reasons[local.reason[2]] == "singular_chart"
    np.testing.assert_allclose(local.focal_length[:2], np.sqrt(15), rtol=2e-6)
    np.testing.assert_allclose(local.actions[:2], ref.actions[:2], rtol=2e-6)
    assert np.all(ref.separation_error[:2] < 1e-12)
    wrong = orbital_actions(m, p, v, method="cylindrical")
    assert not wrong.valid.any() and wrong.reasons[wrong.reason[0]] == "poor_separation"
    rejected = orbital_actions(m, p, v, focal_length=0.5, max_defect=1e-10)
    assert rejected.approximate and not rejected.valid.any()
    with pytest.raises(ValueError, match="spherical"):
        orbital_actions(m, p, v, method="spherical")


def test_symmetric_reference_requires_consent_and_preserves_identifiers():
    stars = tracers([0.5, 0.6, 0.7], polar=0.3)
    m = field() + fit_potential([[1, 1, 0]], [1e7], nmax=0, lmax=2)
    features = StellarKinematics(m, axis=[0, 0, 1])(stars)
    with pytest.raises(ValueError, match="symmetrize"):
        orbital_actions(features)
    high = orbital_actions(features, symmetrize=True, method="adiabatic", gamma=0.3)
    assert high.converged.all() and np.all(high.separation_error > 0.1) and not high.valid.any()
    stars = tracers([0.5, 0.6, 0.7], polar=0.1)
    lower = StellarKinematics(m, axis=[0, 0, 1])(stars)
    a = orbital_actions(lower, symmetrize=True, method="adiabatic", gamma=0.3)
    np.testing.assert_array_equal(a.ids, stars["iord"])
    assert a.approximate and a.symmetrized and a.valid.all()
    codec = ValueCodec(portable_only=True)
    value = codec.decode(codec.encode(a))
    np.testing.assert_array_equal(value.actions, a.actions)
    np.testing.assert_array_equal(value.ids, a.ids)
    assert value.jr.units == a.jr.units
    cold = StellarKinematics(field())(tracers([1, -1]))
    assert np.isnan(orbital_actions(cold).actions).all()


def test_order_doubling_rejects_low_accuracy_and_empty_batches_keep_shapes():
    m = isochrone_potential(1e11, 1)
    a = orbital_actions(m, [8, 0, 0], [5, 2, 1], method="spherical", order=8, rtol=1e-11)
    assert not a.converged[0] and a.reasons[a.reason[0]] == "quadrature_failure"
    assert np.isfinite(a.action_error[0, 0]) and a.jphi[0] == 16
    empty = orbital_actions(m, np.empty((0, 3)), np.empty((0, 3)))
    assert empty.actions.shape == (0, 3)
    with pytest.raises(ValueError, match="units"):
        orbital_actions(m, pynbody.new(star=2))
    stars = tracers([0.5, 0.7], polar=0.25)
    base = orbital_actions(m, stars)
    scaled = orbital_actions(m, SimArray(1000 * np.asarray(stars["pos"]), "pc"), stars["vel"].in_units("m s^-1"))
    np.testing.assert_allclose(base.actions, scaled.actions)


def test_clipped_cylindrical_domain_and_missing_turning_point():
    disk = fit_cylindrical_potential(
        [[0, 0, 0]], [1e11], radii=np.linspace(0, 10, 51), heights=np.linspace(-4, 4, 41), softening=1, mmax=0, nphi=8
    ).axisymmetric()
    result = orbital_actions(
        disk,
        [[5, 0, 0], [11, 0, 0], [5, 0, 0], [5, 0, 0]],
        [[240, 150, 10], [0, 1, 0], [1, 220, 1], [325, 150, 10]],
        method="adiabatic",
        max_defect=1,
    )
    assert result.reasons[result.reason[1]] == "outside_field"
    assert result.valid[0] and result.valid[2]
    assert 8.9 < result.radial_bounds[0, 1] < 9
    assert not result.valid[3] and result.reasons[result.reason[3]] == "no_turning_point"
    assert np.isnan(result.jr[3]) and result.jphi[3] == 750


@pytest.mark.parametrize(
    "options",
    [
        {"method": "other"},
        {"order": 9},
        {"order": 0},
        {"rtol": -1},
        {"gamma": 1},
        {"symmetrize": 1},
        {"focal_length": -1},
        {"method": "spherical", "focal_length": 1},
    ],
)
def test_configuration(options):
    with pytest.raises(ValueError):
        orbital_actions(field(), [1, 0, 0], [1, 2, 3], **options)


def test_small_excursions_use_resolved_potential_differences():
    m = isochrone_potential(1e11, 2, vertical_scale=1)
    r = 6.0
    vc = np.sqrt(-float(m.acceleration([r, 0, 0])[0]) * r)
    dz = 1e-5
    nu = np.sqrt(-float(m.acceleration([r, 0, dz])[2]) / dz)
    eps = np.geomspace(1e-10, 1e-5, 7)
    p = np.outer(np.full(len(eps), r), [1.0, 0, 0])
    v = np.column_stack((np.zeros_like(eps), np.ones_like(eps), eps)) * vc
    a = orbital_actions(m, p, v)
    assert a.valid.all()
    np.testing.assert_allclose(a.frequencies[:, 2], nu, rtol=2e-7)
    np.testing.assert_allclose(a.jz, (vc * eps) ** 2 / (2 * nu), rtol=2e-7)
    m = isochrone_potential(1e11, 2)
    vc = np.sqrt(-float(m.acceleration([r, 0, 0])[0]) * r)
    v = np.column_stack((eps, np.ones_like(eps), np.zeros_like(eps))) * vc
    q = orbital_actions(m, p, v, method="spherical")
    exact = orbital_actions(m, p, v)
    assert q.valid.all() and q.harmonic_limit[0, 0] and not q.harmonic_limit[-1, 0]
    np.testing.assert_allclose(q.jr, exact.jr, rtol=2e-5)
    np.testing.assert_allclose(q.frequencies[:, 0], exact.frequencies[:, 0], rtol=2e-5)


def test_zero_lz_separable_meridional_limits_and_separatrix():
    model = isochrone_potential(1e11, 3, vertical_scale=1)
    r = 6.0
    d2 = 8.0
    vr = 30.0
    critical = np.sqrt(d2 * (vr**2 + 2 * float(model.potential([r, 0, 0]) - model.potential([0, 0, 0])))) / r
    p = np.outer(np.full(3, r), [1.0, 0, 0])
    v = np.column_stack((np.full(3, vr), np.zeros(3), critical * np.array([0.5, 1.4, 1.0])))
    a = orbital_actions(model, p, v, order=128)
    assert a.valid.tolist() == [True, True, False]
    assert a.reasons[a.reason[2]] == "transition"
    assert a.meridional_family.tolist() == [1, 2, 0]
    assert a.radial_bounds[0, 0] == 0 and a.radial_bounds[1, 0] > 0
    assert a.vertical_limit[1] == pytest.approx(0.5 * np.pi)
    assert not a.angle_valid[:, 1].any() and not a.frequency_valid[:, 1].any()
    assert a.frequency_valid[:2, ::2].all()
    for sign in [-1, 1]:
        w = v[:2].copy()
        w[:, 1] = sign * 1e-5
        small = orbital_actions(model, p[:2], w, order=128)
        np.testing.assert_allclose(a.actions[:2, ::2], small.actions[:, ::2], rtol=1e-6, atol=0.0001)
        np.testing.assert_allclose(a.frequencies[:2, ::2], small.frequencies[:, ::2], rtol=2e-6)
        np.testing.assert_allclose(
            np.abs(small.frequencies[:, 1]), [a.frequencies[0, 0] / 2, a.frequencies[1, 2]], rtol=1e-5
        )
    track = model.integrate(p[:2], v[:2], dt=2, steps=320, stride=8, method="dop853", rtol=1e-12, atol=1e-14)
    test = orbital_actions(model, track.position.reshape(-1, 3), track.velocity.reshape(-1, 3))
    assert test.valid.all()
    np.testing.assert_allclose(
        np.asarray(test.actions).reshape(-1, 2, 3)[:, :, ::2] / np.asarray(a.actions[:2, ::2]), 1, rtol=1e-8
    )
    angles = np.asarray(test.angles).reshape(-1, 2, 3)[:, :, ::2]
    predicted = angles[0] + np.asarray(a.frequencies[:2, ::2]) * np.asarray(track.time)[:, None, None] * KPC_PER_MYR
    assert phase_error(angles, predicted).max() < 1e-6


def test_point_mass_in_a_flattened_model_keeps_nonsingular_rows():
    model = isochrone_potential(1e11, 3, vertical_scale=1) + isochrone_potential(1e8, 0)
    sol = orbital_actions(model, [[5, 0, 0], [5, 0, 1]], [[5, 108, 7], [10, 130, 20]], focal_length=2.8)
    assert sol.valid.all() and sol.approximate


def test_point_mass_pericentres_below_one_part_in_a_quadrillion():
    m = isochrone_potential(1e11, 0)
    scale = np.geomspace(1e-13, 1e-8, 9)
    p = np.outer(5 * np.ones_like(scale), [1, 0, 0])
    v = np.column_stack((2.5 * np.ones_like(scale), 200 * scale, 220 * scale))
    a = orbital_actions(m, p, v)
    q = orbital_actions(m, p, v, method="spherical", order=128)
    assert q.valid.all() and q.frequency_valid.all()
    assert (q.radial_bounds[:, 0] < 1e-15).all()
    np.testing.assert_allclose(q.radial_bounds, a.radial_bounds, rtol=1e-10)
    np.testing.assert_allclose(q.actions, a.actions, rtol=1e-10)
    np.testing.assert_allclose(q.frequencies, a.frequencies, rtol=1e-9)
    assert phase_error(q.angles, a.angles).max() < 1e-7


def test_separation_defect_is_independent_of_the_potential_zero():
    field = isochrone_potential(1e11, 4, vertical_scale=1).compile()
    p = [[6, 1, 0], [4, 3, 2], [2, 2, 3], [7, 1, 4], [2, 1, 2]]
    v = [[10, -150, 30], [35, 120, 23], [108, 35, 40], [70, -100, 56], [41, -80, 75]]

    def shifted(q):
        phi, acc = field(q)
        return phi + 1e6, acc

    kw = {"method": "staeckel", "focal_length": 1, "max_defect": 0.03}
    base = orbital_actions(field, p, v, **kw)
    offset = orbital_actions(shifted, p, v, **kw)
    assert base.valid.any() and not base.valid.all()
    np.testing.assert_allclose(offset.separation_error, base.separation_error, atol=1e-10)
    np.testing.assert_array_equal(offset.reason, base.reason)
    np.testing.assert_allclose(offset.energy, base.energy + 1e6)
    np.testing.assert_allclose(offset.actions, base.actions, atol=1e-9)


def test_adiabatic_order_error_propagates_vertical_action_into_corrected_radial_motion():
    m = isochrone_potential(1e11, 4, vertical_scale=1)
    settings = {"method": "adiabatic", "gamma": 1, "max_defect": 5, "rtol": 0.1}
    p, v = [[4, 3, 2], [2, 2, 3], [4, 0, 0]], [[35, 120, 23], [108, 35, 40], [10, 120, 0]]
    coarse = orbital_actions(m, p, v, order=8, **settings)
    fine = orbital_actions(m, p, v, order=16, **settings)
    assert fine.valid.all() and coarse.valid.all()
    np.testing.assert_allclose(fine.action_error, abs(fine.actions - coarse.actions), atol=1e-10)


def test_confocal_sum_uses_precision_of_squared_scales():
    focus = 0.479635
    thin = isochrone_potential(1e10, np.hypot(0.02, focus), vertical_scale=0.02)
    wide = isochrone_potential(2e11, np.hypot(6, focus), vertical_scale=6)
    other = isochrone_potential(2e11, np.hypot(6, focus * 1.00001), vertical_scale=6)
    p, v = [6, 0, 0.3], [35, 120, 30]
    for m in (thin + wide, wide + thin):
        result = orbital_actions(m, p, v, order=128)
        assert not result.approximate and result.valid[0]
        assert result.focal_length[0] == pytest.approx(focus)
    assert orbital_actions(thin + other, p, v).approximate


@pytest.mark.parametrize("b,method", [(3.0, "auto"), (3.0, "spherical"), (1.0, "auto"), (None, "cylindrical")])
@pytest.mark.parametrize("direction", [-1, 1])
def test_canonical_poisson_brackets_include_cross_derivatives(b, method, direction):
    # Advancing the phases linearly checks only one direction. Perturb all
    # six phase coordinates to verify all canonical Poisson brackets.
    model = oscillator if b is None else isochrone_potential(1e11, 3, vertical_scale=b)
    speed = 5 if b is None else 100
    point = np.array([4.0, 2, 1, 51, direction * 95, 35])
    if b is None:
        point[3:] *= 0.08
    h = 1.0e-3
    step = np.diag([5] * 3 + [speed] * 3) * h
    samples = point + np.concatenate((step, -step, 2 * step, -2 * step))
    a = orbital_actions(model, samples[:, :3], samples[:, 3:], method=method)
    assert a.angle_valid.all() and not a.approximate
    actions = np.asarray(a.actions).reshape(4, 6, 3) / (5 * speed)
    angles = np.asarray(a.angles).reshape(4, 6, 3)

    def difference(i):
        phase = np.angle(np.exp(1j * (angles[i] - angles[i + 1])))
        return np.hstack((phase, actions[i] - actions[i + 1])).T

    jac = (8 * difference(0) - difference(2)) / (12 * h)
    zero, eye = np.zeros((3, 3)), np.eye(3)
    form = np.block([[zero, eye], [-eye, zero]])
    np.testing.assert_allclose(jac @ form @ jac.T, form, atol=2e-5)


@pytest.mark.parametrize("b,method", [(3.0, "auto"), (3.0, "spherical"), (1.0, "auto")])
def test_deep_core_still_resolves_eccentric_motion_when_absolute_potential_rounds_flat(b, method):
    m = isochrone_potential(1.0e11, 3.0, vertical_scale=b)
    omega = np.sqrt(m.gravity * 1.0e11 / (3 * (3 + b) ** 2))
    nu = omega * np.sqrt(3 / b)
    radii = 3.0 * np.geomspace(1.0e-11, 1.0e-5, 7)
    p = np.outer(radii, [1.0, 0.0, 0.0])
    v = np.outer(omega * radii, [0.5, -0.8, 0.3])
    a = orbital_actions(m, p, v, method=method)
    assert a.valid.all() and a.angle_valid.all() and (a.eccentricity > 0.1).all()
    if b == 3:
        angular = np.hypot(0.8, 0.3)
        jr = ((1 + 0.5**2 + 0.8**2 + 0.3**2) / 2 - angular) / 2
        jz = angular - 0.8
    else:
        jr = ((1 + 0.5**2 + 0.8**2) / 2 - 0.8) / 2
        jz = 0.5 * 0.3**2 * omega / nu
    expected = np.outer(omega * radii**2, [jr, -0.8, jz])
    np.testing.assert_allclose(a.actions, expected, rtol=2.0e-8, atol=0)
    np.testing.assert_allclose(a.frequencies, np.tile([2 * omega, -omega, nu], (len(p), 1)), rtol=2.0e-7)
    assert phase_error(a.angles, a.angles[0]).max() < 2.0e-6


@pytest.mark.parametrize("method", ["isochrone", "spherical"])
def test_rotating_a_radial_line_does_not_create_an_orbital_plane_or_avoid_a_collision(method):
    p = np.random.default_rng(804).uniform(-6, 6, (20, 3))
    v = 4.117 * p
    axis = [0.34, 0.91, 0.12]
    a = orbital_actions(isochrone_potential(1e11, 3), p, v, axis=axis, method=method)
    assert a.valid.all() and a.angle_valid[:, 0].all()
    assert not a.angle_valid[:, 1:].any() and not a.frequency_valid[:, 1:].any()
    assert (a.radial_bounds[:, 0] == 0).all()
    assert (a.jz == 0).all()
    collision = orbital_actions(isochrone_potential(1e11, 0), p, v, axis=axis, method=method)
    assert not collision.valid.any()
    assert {collision.reasons[i] for i in collision.reason} == {"singular_chart"}


def test_interior_coupling_cannot_hide_between_equal_corner_values():
    # Along z=0 or R=1 both cuts are harmonic. Lz=2 gives radial
    # turning points 1 and 2, where the added coupling vanishes.
    def field(pos):
        x, y, z = pos.T
        r2 = x * x + y * y
        coupling = 0.1 * (r2 - 1) * (r2 - 4)
        phi = 0.5 * r2 + (0.5 + coupling) * z**2
        radial = 1 + 0.2 * (2 * r2 - 5) * z**2
        return phi, -np.column_stack((radial * x, radial * y, (1 + 2 * coupling) * z))

    result = orbital_actions(field, [1, 0, 0], [0, 2, 1], method="cylindrical")
    assert result.converged[0] and result.separation_error[0] > 0.1
    assert result.reasons[result.reason[0]] == "poor_separation"
    assert np.isnan(result.jr[0]) and np.isnan(result.jz[0]) and result.jphi[0] == 2


@pytest.mark.parametrize("scale", [0.0, 2.0])
@pytest.mark.parametrize("order", [64, 128])
def test_narrow_spherical_intervals_retain_time_and_phase_at_both_turns(scale, order):
    m = isochrone_potential(1e11, scale)
    r = np.tile([0.2, 1.0, 3.0, 10.0], 24)
    p = np.outer(r, [1, 0, 0])
    vc = np.sqrt(-np.asarray(m.acceleration(p))[:, 0] * r)
    kick = np.geomspace(1e-7, 1e-2, len(r))
    phase = np.random.default_rng(761).uniform(-np.pi, np.pi, len(r))
    speed = vc * (1 + kick * np.sin(phase))
    v = np.column_stack((vc * kick * np.cos(phase), 0.8 * speed, 0.6 * speed))
    # Include an exact apocentre and an eccentric row in the same batch.
    v[-2:, 0] = 0
    v[-2:, 1:] = np.outer(vc[-2:] * [1 - 2.82e-5, 0.3], [0.8, 0.6])
    analytic = orbital_actions(m, p, v)
    result = orbital_actions(m, p, v, method="spherical", order=order)
    assert result.valid.all() and result.frequency_valid.all() and result.angle_valid.all()
    np.testing.assert_allclose(result.frequencies, analytic.frequencies, rtol=2e-7, atol=0)
    assert phase_error(result.angles, analytic.angles).max() < 4e-6


@pytest.mark.parametrize("method", ["cylindrical", "staeckel"])
def test_cold_axisymmetric_oscillations_recover_the_three_epicyclic_rates(method):
    # Prescribe the guiding radius and Lz so the finite-amplitude
    # frequency correction is quadratic in the relative excursion.
    rg = np.tile([0.2, 1.0, 3.0, 10.0], 24)
    if method == "cylindrical":
        model = oscillator
        kappa, omega, nu = np.broadcast_to([[4.0, 2.0, 3.0]], (len(rg), 3)).T
    else:
        model = isochrone_potential(1e11, 4, vertical_scale=1)
        h = np.hypot(4, rg)
        omega = np.sqrt(model.gravity * 1e11 / h) / (1 + h)
        kappa = omega * np.sqrt(4 - (rg / h) ** 2 - 2 * rg**2 / (h * (1 + h)))
        nu = omega * np.sqrt((h + 16) / (h + 1))
    phase = np.random.default_rng(942).uniform(0, 2 * np.pi, len(rg))
    amp = rg * np.geomspace(1e-7, 1e-4, len(rg))
    r = rg - amp * np.cos(phase)
    p = np.outer(r, [1, 0, 0])
    v = np.column_stack((kappa * amp * np.sin(phase), omega * rg**2 / r, np.zeros_like(r)))
    a = orbital_actions(model, p, v, method=method, order=128)
    assert a.valid.all() and a.frequency_valid.all() and a.angle_valid[:, :2].all()
    assert not a.angle_valid[:, 2].any()
    np.testing.assert_allclose(a.frequencies, np.column_stack((kappa, omega, nu)), rtol=2e-7, atol=0)
    np.testing.assert_allclose(a.jr, kappa * amp**2 / 2, rtol=3e-4, atol=0)
    assert phase_error(a.angles[:, 0], phase).max() < 4e-4


@pytest.mark.parametrize("sign", [-1, 1])
def test_resolved_meridional_limits_at_extremely_small_nonzero_lz(sign):
    # At either side of Lz=0 a box loses |Lz|/2 of radial action,
    # while a loop loses |Lz| of vertical action to first order.
    m = isochrone_potential(1e11, 3, vertical_scale=1)
    p = np.tile([6.0, 0, 0], (2, 1))
    v = np.array([[30.0, 0, 50], [30.0, 0, 200]])
    zero = orbital_actions(m, p, v, order=128)
    assert zero.meridional_family.tolist() == [1, 2]
    for speed in [2e-10, 5e-9, 1e-7]:
        v[:, 1] = sign * speed
        a = orbital_actions(m, p, v, order=128)
        assert a.valid.all() and a.angle_valid.all() and a.frequency_valid.all()
        np.testing.assert_allclose(a.frequencies[:, ::2], zero.frequencies[:, ::2], rtol=2e-8)
        expected = np.array([zero.frequencies[0, 0] / 2, zero.frequencies[1, 2]])
        np.testing.assert_allclose(a.frequencies[:, 1], sign * expected, rtol=2e-8)
        loss = np.asarray(zero.actions[:, ::2]) - np.asarray(a.actions[:, ::2])
        np.testing.assert_allclose(loss, 6 * speed * np.diag([0.5, 1.0]), atol=2e-11, rtol=1e-6)


def test_confocal_actions_at_the_meridional_transition_match_factored_quartic():
    # Fix GM exactly. The double precision value of vz matters here.
    # With a=3 and b=1, factor
    # F(q)=2[E(q²-a²)+GM q-I](q²-a²)-(a²-b²)Lz²,
    # using I from the upward equator crossing. The reference integrates
    # sqrt(F(q)) q / (|q²-a²| sqrt(q²-b²)) and its derivatives between
    # the two outer roots and between b and the inner positive root.
    # Roots were bisected at 74 decimal digits before adaptive quadrature.
    components = isochrone_potential(1, 3, vertical_scale=1).components
    m = PotentialModel(gravity=1.0, components=components)
    a = orbital_actions(m, [6, 0, 0], [0.05, 1e-12, 0.23239630179042212], order=128)
    assert a.valid[0] and a.near_transition[0] and a.meridional_family[0] == 0
    np.testing.assert_allclose(a.actions[0], [0.27322949523598244, 6e-12, 0.8372282110914065], rtol=1e-10)
    np.testing.assert_allclose(
        a.frequencies[0], [0.09707926918961361, 0.049483243569032276, 0.05042687038808294], rtol=2e-8
    )
    expected = [2.613520728557618, 6.0224718162978785, 6.0257943507636025]
    assert phase_error(a.angles[0], expected).max() < 2e-8
