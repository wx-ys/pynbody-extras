"""Compare first apocentres with independent orbit integration in a growing point mass."""

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from scipy.integrate import solve_ivp

from pynbodyext.properties import particle_trajectories, splashback_events, splashback_radius


def _growing_halo(gamma):
    # A matter-dominated reference density sets R200m and the crossing time.
    # The prescribed central force is a controlled experiment, with no claim
    # that it describes the internal mass profile of a cosmological halo.
    gravity = units.G.in_units("kpc^3 Gyr^-2 Msol^-1")
    m0 = 4 * 200**3 / (gravity * 3**2)

    def mass(t):
        return m0 * (t / 10) ** (2 * gamma / 3)

    def force(t, state):
        x, v = state[:2], state[2:]
        return np.concatenate((v, -gravity * mass(t) * x / np.linalg.norm(x) ** 3))

    def radial_turn(t, state):
        return state[:2] @ state[2:]

    t = np.arange(170, 329) / 20
    axes = np.vstack([np.eye(3), -np.eye(3)])
    xyz = np.empty((len(t), len(axes), 3))
    velocity = np.empty_like(xyz)
    truth = []
    for j, (axis, speed) in enumerate(zip(axes, [0.42, 0.48, 0.53, 0.58, 0.63, 0.68], strict=True)):
        # Entry speed depends on direction. The entry radius is 200 kpc at 10 Gyr.
        state = np.array([200.0, 0, -speed * 200 / 1.5, 0.5 * 200 / 1.5])
        options = {"rtol": 1e-10, "atol": 1e-12, "method": "DOP853", "dense_output": True}
        before = solve_ivp(force, (10, t[0]), state, **options)
        after = solve_ivp(force, (10, t[-1]), state, events=radial_turn, **options)
        assert before.success and after.success
        turn = after.y_events[0][1]
        truth.append((after.t_events[0][1], np.linalg.norm(turn[:2])))
        orbit = np.hstack([before.sol(t[t < 10]), after.sol(t[t >= 10])]).T
        basis = np.vstack((axis, np.roll(axis, 1)))
        xyz[:, j] = orbit[:, :2] @ basis
        velocity[:, j] = orbit[:, 2:] @ basis

    frames = {
        k: {
            "position": SimArray(xyz[k], "kpc"),
            "velocity": SimArray(velocity[k], "kpc Gyr^-1"),
            "ids": tuple(range(len(axes))),
            "present": np.ones(len(axes), dtype=bool),
            "id_field": "iord",
            "fields": {},
        }
        for k in range(len(t))
    }
    rho = 1 / (6 * np.pi * gravity * t**2)
    reference = (3 * mass(t) / (4 * np.pi * 200 * rho)) ** (1 / 3)
    events = splashback_events(
        particle_trajectories(frames),
        dict(enumerate(reference)),
        times_gyr=dict(enumerate(t)),
        max_step_gyr=0.05,
        coverage_kpc=500,
        velocity_frame="proper",
    )
    target = np.flatnonzero(t == 13.25)[0]
    # One deterministic trajectory per direction suffices for this geometry check.
    result = splashback_radius(
        events,
        target,
        masses_msol=dict(enumerate(mass(t))),
        scale_factors=dict(enumerate((t / 17) ** (2 / 3))),
        directions=axes,
        min_effective=1,
        min_time_weight=0,
    )
    return events, result, np.array(truth), reference[target]


def test_directional_radii_and_growth_in_an_evolving_potential():
    ratios = []
    for gamma in (0, 1, 2):
        events, result, truth, radius = _growing_halo(gamma)
        assert result.status == result.growth_status == "ok" and result.count == 6
        assert result.warnings == ()
        np.testing.assert_allclose(result.gamma, gamma, atol=1e-11)
        np.testing.assert_allclose(result.dynamical_time_gyr, 0.3 * 13.25, rtol=1e-12)
        np.testing.assert_allclose(events.apocentre_time, truth[:, 0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(result.sector_radius, truth[:, 1], rtol=1e-6)
        np.testing.assert_allclose(result.volume_radius, np.mean(truth[:, 1] ** 3) ** (1 / 3), rtol=1e-6)
        np.testing.assert_allclose(result.angular_scatter, np.std(truth[:, 1]) / np.mean(truth[:, 1]), rtol=1e-5)
        ratios.append(float(result.volume_radius) / radius)
    assert np.all(np.diff(ratios) < 0)
