"""Conservation, clock units, the rotating frame and numerical order of orbit integration."""

import json

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from scipy.integrate import solve_ivp

from pynbodyext.calculate import CalculatorBase, Pipeline, ValueCodec
from pynbodyext.properties import OrbitIntegration, OrbitTrack, PotentialExpansion, fit_potential, integrate_orbit

FACTOR = units.Unit("Myr").ratio("kpc s km^-1")


def test_selected_snapshot_initial_conditions_are_physical_and_detached():
    sim = pynbody.new(star=7)
    sim.properties.update(a=0.5, h=0.7)
    q = np.random.default_rng(77).normal(size=(7, 3))
    sim["pos"] = SimArray(2 * q, "kpc a")
    sim["mass"] = SimArray(np.full(len(q), 1e7), "Msol")
    sim["vel"] = SimArray(1e4 * q, "m s^-1")
    model = fit_potential(sim)
    result = model.integrate(sim.star[::2], dt=0.25, steps=40)
    ref = integrate_orbit(model, sim["pos"][::2], sim["vel"][::2], dt=0.25, steps=40)
    sim["vel"][:] = 0
    np.testing.assert_allclose(result.position, ref.position)
    np.testing.assert_allclose(result.position[0], q[::2], rtol=2e-6)
    np.testing.assert_allclose(result.velocity[0], q[::2] * 10, rtol=2e-6)
    with pytest.raises(ValueError, match="units"):
        model.integrate(pynbody.new(star=1), dt=0.25, steps=4)
    with pytest.raises(ValueError, match="velocity"):
        model.integrate([1, 0, 0], dt=0.25, steps=4)


def quadratic(omega):
    def field(q):
        k = np.asarray(omega) ** 2
        return 0.5 * (k * q * q).sum(axis=1), -k * q

    return field


def test_exact_free_drift_units_and_stride():
    pos = SimArray([2000.0, 0, 0], "pc")
    vel = SimArray([0.0, 1e5, 0], "m s^-1")
    track = integrate_orbit(quadratic(0.0), pos, vel, dt="0.001 Gyr", steps=32, stride=4, start=1)
    assert isinstance(track, OrbitTrack)
    assert track.position.shape == track.velocity.shape == (9, 1, 3)
    np.testing.assert_allclose(track.time, np.arange(9) * 4 + 1)
    np.testing.assert_allclose(track.position[:, 0, 1], np.arange(9) * 4 * 100 * FACTOR)
    np.testing.assert_allclose(track.angular_momentum[:, 0, 2], 200)
    np.testing.assert_allclose(track.energy, 5000.0)
    np.testing.assert_allclose(track.max_relative_error, [0])
    assert track.dt.units == units.Unit("Myr")
    assert track.energy.units == units.Unit("km^2 s^-2")
    assert track.position.units == units.Unit("kpc")
    assert track.invariant == "energy"
    assert track.force_evaluations == 33
    assert track.steps == 32 and track.stride == 4
    np.testing.assert_array_equal(pos, [2000, 0, 0])
    np.testing.assert_array_equal(vel, [0, 1e5, 0])


@pytest.mark.parametrize("method,order", [("leapfrog", 2), ("yoshida4", 4)])
def test_convergence_and_reversibility(method, order):
    q = np.array([[1.0, 0, 0.1], [-1.0, 2.0, 3.0]])
    v = np.array([[0.0, 80.0, 8.0], [45.0, 5.0, 35.0]])
    omega = np.array([120.0, 100.0, 90.0])
    field = quadratic(omega)
    exact = q * np.cos(omega * 40 * FACTOR) + v / omega * np.sin(omega * 40 * FACTOR)
    coarse = integrate_orbit(field, q, v, dt=1, steps=40, method=method)
    fine = integrate_orbit(field, q, v, dt=0.5, steps=80, method=method)

    def delta(t):
        return np.linalg.norm(np.asarray(t.position[-1]) - exact)

    assert 0.9 * 2**order < delta(coarse) / delta(fine) < 1.1 * 2**order
    assert np.all(fine.max_relative_error < coarse.max_relative_error)
    np.testing.assert_allclose(fine.max_relative_error, np.max(fine.relative_error, axis=0))
    back = integrate_orbit(field, fine.position[-1], fine.velocity[-1], dt=-0.5, steps=80, start=40, method=method)
    np.testing.assert_allclose(back.position[-1], q, atol=2e-13)
    np.testing.assert_allclose(back.velocity[-1], v, atol=1e-11)
    assert float(back.time[-1]) == pytest.approx(0.0)


def test_rotating_anisotropic_oscillator_against_independent_ode():
    omega = 32.0
    phase = 0.37
    start = 17.0
    freq = np.array([120.0, 155.0, 70.0])
    w = np.array([1.0, -0.5, 0.08, 12.0, 118.0, -12.0])

    def rhs(t, y):
        theta = phase + omega * FACTOR * t
        c, s = np.cos(theta), np.sin(theta)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        return FACTOR * np.r_[y[3:], -r @ np.diag(freq**2) @ r.T @ y[:3]]

    options = {"phase": phase, "pattern_speed": SimArray(omega * FACTOR, "Myr^-1"), "method": "yoshida4"}
    track = integrate_orbit(quadratic(freq), w[:3], w[3:], dt=0.125, steps=1280, start=start, **options)
    ref = solve_ivp(
        rhs, (start, start + 160), w, method="DOP853", rtol=1e-12, atol=1e-13, t_eval=np.asarray(track.time)
    )
    assert ref.success
    np.testing.assert_allclose(track.position[:, 0], ref.y[:3].T, atol=3e-7)
    np.testing.assert_allclose(track.velocity[:, 0], ref.y[3:].T, atol=4e-5)
    assert track.invariant == "jacobi"
    assert track.max_relative_error[0] < 2e-7
    assert np.ptp(np.asarray(track.energy[:, 0])) > 500.0
    q, v = track.in_frame("rotating")
    rotating_j = 0.5 * (
        (np.asarray(v) ** 2 + (np.asarray(q) * freq) ** 2).sum(axis=2)
        - omega**2 * (np.asarray(q[:, :, :2]) ** 2).sum(axis=2)
    )
    np.testing.assert_allclose(track.jacobi, rotating_j, rtol=3e-14)
    reverse = integrate_orbit(
        quadratic(freq), track.position[-1], track.velocity[-1], dt=-0.125, steps=1280, start=track.time[-1], **options
    )
    np.testing.assert_allclose(reverse.position[-1, 0], w[:3], atol=2e-12)
    np.testing.assert_allclose(reverse.velocity[-1, 0], w[3:], atol=2e-10)


def test_monopole_circular_orbit_and_calculator_pipeline():
    sim = pynbody.new(dm=1)
    sim["mass"] = SimArray([1e10], "Msol")
    sim["pos"] = SimArray([[2.0, 0, 0]], "kpc")
    src = PotentialExpansion(1.0, lmax=0, nmax=0)
    m = fit_potential(sim, scale_radius=1, lmax=0, nmax=0)
    speed = np.sqrt(units.G.in_units("kpc km^2 s^-2 Msol^-1") * 1e10 * 2 / 9)
    x = SimArray(np.tile([2000.0, 0.0, 0.0], (200, 1)), "pc")
    v = np.tile([0.0, speed, 0.0], (200, 1))
    orbit = OrbitIntegration(x, v, source=src, dt=0.5, steps=256, stride=8)
    x[:] = 0
    graph = Pipeline({"field": src, "orbit": orbit})
    clone = CalculatorBase.from_key(graph.signature_key)
    assert clone.signature_key == graph.signature_key
    values = clone(sim)
    codec = ValueCodec(portable_only=True)
    track = codec.decode(json.loads(json.dumps(codec.encode(values["orbit"]))))
    assert isinstance(track, OrbitTrack)
    expected = m.integrate([2, 0, 0], [0, speed, 0], dt=0.5, steps=256, stride=8)
    np.testing.assert_allclose(track.position[:, 0], expected.position[:, 0])
    np.testing.assert_allclose(np.linalg.norm(track.position, axis=2), 2, atol=0.001)
    np.testing.assert_allclose(track.angular_momentum[:, :, 2], 2 * speed, rtol=1e-12)


def test_zero_energy_is_not_reported_as_a_relative_success():
    data = integrate_orbit(quadratic(0), [0, 0, 0], [0, 0, 0], dt=1, steps=1)
    assert np.isnan(data.max_relative_error).all()
    np.testing.assert_array_equal(data.invariant_error, 0)


def test_rotating_coordinates_respect_converted_units():
    track = integrate_orbit(quadratic(15), [1, 0, 0], [0, 1, 0], dt=1, steps=32, pattern_speed=12, phase=0.5)
    ref = track.in_frame()
    for name, unit in [
        ("position", "pc"),
        ("velocity", "m s^-1"),
        ("time", "Gyr"),
        ("pattern_speed", "Myr^-1"),
        ("phase", "deg"),
    ]:
        track[name] = track[name].in_units(unit)
    for actual, expected in zip(track.in_frame(), ref, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize(
    "option",
    [
        {"steps": True},
        {"dt": 0},
        {"steps": -1},
        {"method": "bad"},
        {"pattern_speed": np.inf},
        {"stride": 3},
        {"phase": np.nan},
    ],
)
def test_invalid_settings(option):
    with pytest.raises(ValueError):
        integrate_orbit(quadratic(1), [1, 0, 0], [0, 0, 0], **({"dt": 1, "steps": 8} | option))


@pytest.mark.parametrize("field", [lambda p: (0.0, -p), lambda p: (p[:, 0], p[:, 0]), lambda p: (p[:, 0], p * np.nan)])
def test_invalid_fields_are_rejected(field):
    with pytest.raises(ValueError):
        integrate_orbit(field, [1, 0, 0], [0, 0, 0], dt=1, steps=2)


def test_adaptive_pericentre_resolution_and_uniform_samples():
    def kepler(q):
        r = np.linalg.norm(q, axis=1)
        return -4.0e4 / r, -4.0e4 * q / r[:, None] ** 3

    pos, vel = [2.0, 0.0, 0.0], [0.0, 50.0, 0.0]
    opts = {"dt": 1.0, "steps": 200, "stride": 2}
    adaptive = integrate_orbit(kepler, pos, vel, method="dop853", rtol=1e-10, atol=1e-12, **opts)
    coarse = integrate_orbit(kepler, pos, vel, **opts)
    assert adaptive.max_relative_error[0] < 3e-8
    assert adaptive.max_relative_error[0] < coarse.max_relative_error[0] / 10000
    assert np.min(adaptive.accepted_dt) < 0.1
    assert np.max(adaptive.accepted_dt) <= 1 + 1.0e-12
    assert float(adaptive.accepted_dt.sum()) == pytest.approx(200)
    np.testing.assert_allclose(adaptive.time, np.arange(101) * 2.0)
    assert adaptive.force_evaluations > 10 * len(adaptive.accepted_dt)
    assert float(adaptive.atol) == 1e-12 and float(adaptive.rtol) == 1e-10
    reverse = integrate_orbit(
        kepler,
        adaptive.position[-1],
        adaptive.velocity[-1],
        dt=-1,
        steps=200,
        start=200,
        method="dop853",
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert (reverse.accepted_dt < 0).all()
    np.testing.assert_allclose(reverse.position[-1, 0], pos, atol=2.0e-6)
    np.testing.assert_allclose(reverse.velocity[-1, 0], vel, atol=3.0e-4)


@pytest.mark.parametrize(
    "options", [{"rtol": 1e-8}, {"method": "dop853", "rtol": -1.0}, {"method": "dop853", "atol": 0.0}]
)
def test_tolerances_must_apply_and_be_positive(options):
    with pytest.raises(ValueError):
        integrate_orbit(quadratic(1.0), [1.0, 0, 0], [0, 0, 0], dt=1.0, steps=16, **options)
