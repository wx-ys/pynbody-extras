"""Kepler orbits independently test cadence, physical velocities and angular progress."""

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.properties import particle_trajectories, splashback_events


def _kepler(n, eccentricity=0.65, *, moving=False, jitter=0):
    # One period is two Gyr, the semimajor axis is 10 kpc. Translate periapse
    # by up to half an output to probe both sides of each turning point.
    t = np.arange(0, 1.49, 1 / n) * 2
    t[1:] += np.random.default_rng(3).uniform(-jitter, jitter, len(t) - 1) * 2 / n
    peri = 1 + np.linspace(-0.49, 0.49, 129) * 2 / n
    e = eccentricity
    mean = np.pi * (t[:, None] - peri)
    anomaly = mean.copy()
    for _ in range(30):
        anomaly -= (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
    np.testing.assert_allclose(anomaly - e * np.sin(anomaly), mean, atol=1e-12)
    scale = np.sqrt(1 - e**2)
    xyz = 10 * np.stack((np.cos(anomaly) - e, scale * np.sin(anomaly), np.zeros_like(mean)), axis=2)
    deriv = np.pi / (1 - e * np.cos(anomaly))
    vel = 10 * np.stack((-np.sin(anomaly) * deriv, scale * np.cos(anomaly) * deriv, np.zeros_like(mean)), axis=2)
    vel *= units.Unit("kpc Gyr^-1").ratio("km s^-1")
    centers = np.stack((98 + 3 * t, 17 - 4 * t, 5 + t), axis=1)
    expansion = 120 / (1 + t)
    cv = np.array([3, -4, 1]) * units.Unit("kpc Gyr^-1").ratio("km s^-1") - centers * expansion[:, None] / 1000
    if moving:
        vel += cv[:, None] - expansion[:, None, None] * xyz / 1000
        xyz = (xyz + centers[:, None]) % 100
    frames = {
        i: {
            "ids": tuple(range(len(peri))),
            "id_field": "iord",
            "present": np.ones(len(peri), bool),
            "position": SimArray(xyz[i], "kpc"),
            "velocity": SimArray(vel[i], "km s^-1"),
            "fields": {},
        }
        for i in range(len(t))
    }
    options = {"times_gyr": dict(enumerate(t)), "max_step_gyr": 3 / n, "coverage_kpc": 22}
    if moving:
        options.update(
            centers_kpc=dict(enumerate(centers)),
            boxsize_kpc=100,
            center_velocities_kms=dict(enumerate(cv)),
            hubble_kms_mpc=dict(enumerate(expansion)),
        )
    return particle_trajectories(frames), options, peri


def test_fast_eccentric_passages_can_turn_back_toward_the_infall_direction():
    tracks, options, _ = _kepler(24, 0.9)
    result = splashback_events(tracks, 10, **options)
    assert np.all(np.isfinite(result.apocentre_radius))
    np.testing.assert_allclose(result.apocentre_radius, 19, rtol=2e-5)
    # Coarse pericentres can have large radius errors even with a good apocentre.
    assert np.median(result.pericentre_span) > 1


@pytest.mark.parametrize("velocity", [False, True])
def test_turn_errors_decrease_under_cadence_refinement(velocity):
    errors = []
    for n in (12, 24, 48):
        tracks, kw, peri = _kepler(n)
        result = splashback_events(tracks, 10, velocity_frame="proper" if velocity else None, **kw)
        assert all(reason is None for reason in result.reasons)
        assert np.all(np.asarray(result.pericentre_time) < result.apocentre_time)
        errors.append(
            [
                np.max(np.abs(x / target - 1))
                for x, target in [
                    (np.asarray(result.pericentre_radius), 3.5),
                    (np.asarray(result.apocentre_radius), 16.5),
                    (np.asarray(result.pericentre_time), peri),
                    (np.asarray(result.apocentre_time), peri + 1),
                ]
            ]
        )
    assert np.all(np.diff(errors, axis=0) < 0)
    assert errors[1][0] < (0.004 if velocity else 0.045)
    assert errors[1][1] < 4e-6


def test_peculiar_velocities_match_proper_in_a_moving_periodic_frame():
    rest, kw, _ = _kepler(36, jitter=0.2)
    moving, frame, _ = _kepler(36, moving=True, jitter=0.2)
    before = moving.velocity.copy()
    moving.position.convert_units("pc")
    moving.velocity.convert_units("m s^-1")
    a = splashback_events(rest, 10, velocity_frame="proper", **kw)
    b = splashback_events(moving, 10, velocity_frame="peculiar", **frame)
    for name in ("pericentre_time", "pericentre_radius", "apocentre_time", "apocentre_radius", "direction"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-10)
    np.testing.assert_allclose(moving.velocity.in_units("km s^-1"), before)
    assert b.velocity_frame == "peculiar"


def test_inconsistent_velocities_do_not_silently_fall_back_to_positions():
    tracks, options, _ = _kepler(24)
    tracks.velocity[:] = 0
    result = splashback_events(tracks, 10, velocity_frame="proper", **options)
    assert np.isnan(result.apocentre_time).all()
    assert set(result.reasons) == {"pericentre_velocity_conflict"}
    for wrong in [
        {"velocity_frame": "peculiar"},
        {"velocity_frame": "proper", "hubble_kms_mpc": 70},
        {"velocity_frame": "guess"},
        {"center_velocities_kms": {0: np.zeros(3)}},
    ]:
        with pytest.raises(ValueError):
            splashback_events(tracks, 10, **options, **wrong)


def test_turn_results_record_the_input_frame_and_decision_thresholds():
    tracks, kw, _ = _kepler(24, moving=True)
    events = splashback_events(
        tracks, 10, velocity_frame="peculiar", min_excursion=0.035, max_pericentre_cos=0.75, **kw
    )
    assert events.max_step_gyr == pytest.approx(0.125) and events.max_snapshot_gap == 1
    assert events.min_excursion == 0.035 and events.max_pericentre_cos == 0.75
    np.testing.assert_allclose(events.hubble_kms_mpc, list(kw["hubble_kms_mpc"].values()))
    np.testing.assert_allclose(events.center_velocities_kms, list(kw["center_velocities_kms"].values()))
