"""Coverage, statistical conditioning and angular cell controls for orbital radii."""

from dataclasses import replace

import numpy as np
import pytest
from pynbody import units
from pynbody.array import SimArray
from test_splashback import CLOCK, ORBIT, _tracks

from pynbodyext.properties import splashback_events, splashback_radius


def _cells():
    axes = np.vstack((np.eye(3), -np.eye(3)))
    factors = np.repeat([0.92, 1.08, 0.97, 1.15, 1, 1.03], [14, 26, 21, 22, 16, 18])
    directions = np.repeat(axes, [14, 26, 21, 22, 16, 18], axis=0)
    sample = _tracks(ORBIT[:, None] * factors, axes=-directions)
    return splashback_events(sample, 10, times_gyr=CLOCK), axes


def test_non_spherical_volume_integrates_solid_angle_independently_of_particle_abundance():
    events, axes = _cells()
    result = splashback_radius(events, 7, dynamical_time_gyr=4, directions=axes, resamples=16)
    expected = 12 * np.array([0.92, 1.08, 0.97, 1.15, 1, 1.03])
    np.testing.assert_allclose(result.sector_radius, expected)
    np.testing.assert_allclose(result.solid_angles.in_units("sr"), 4 * np.pi / 6)
    assert float(result.volume_radius) == pytest.approx(np.mean(expected**3) ** (1 / 3))
    assert result.angular_scatter == pytest.approx(np.std(expected) / np.mean(expected))
    assert float(result.volume_radius) != pytest.approx(float(result.mean))
    np.testing.assert_allclose(result.volume_interval, np.repeat(float(result.volume_radius), 2))


def test_partial_sky_and_coplanar_sites_never_imply_an_enclosed_volume():
    events, axes = _cells()
    for directions, threshold, warning in [
        (axes, 17, "incomplete_directions"),
        (axes[[0, 1, 3, 4]], 5, "open_angular_grid"),
    ]:
        result = splashback_radius(events, 7, dynamical_time_gyr=4, directions=directions, min_effective=threshold)
        assert np.isnan(result.volume_radius) and np.isnan(result.angular_scatter)
        assert warning in result.warnings
        assert np.isfinite(result.radius)


def test_time_kernel_rejects_a_distant_pile_up_and_keeps_weighted_event_age():
    events, _ = _cells()
    result = splashback_radius(events, 5, dynamical_time_gyr=4)
    assert result.effective_count > 100 and 0 < result.time_weight < 3
    assert result.status == "weak_time_support" and np.isnan(result.radius)
    assert result.weighted_time_gyr == pytest.approx(7.25)
    assert "time_window_clipped" in result.warnings
    permissive = splashback_radius(events, 5, dynamical_time_gyr=4, min_time_weight=0)
    assert permissive.status == "ok" and np.isfinite(permissive.radius)


def test_combined_time_and_user_weights_and_missing_growth_do_not_depend_on_particle_order():
    events, _ = _cells()
    n = len(events.ids)
    age = np.linspace(3, 11, n)
    r = np.linspace(8, 24, n)
    events = replace(events, apocentre_time=SimArray(age * 1000, "Myr"), apocentre_radius=SimArray(r * 1000, "pc"))
    weights = np.linspace(0, 2, n)
    weights[10:35] = 0
    result = splashback_radius(
        events,
        7,
        dynamical_time_gyr=5,
        weights=weights,
        percentile=83,
        scale_factors={7: 1},
        masses_msol={7: 2e10},
        min_effective=3,
    )
    keep = (abs(age - 7) <= 3) & (weights > 0)
    expected = weights[keep] * np.exp(-0.5 * (age[keep] - 7) ** 2)
    np.testing.assert_array_equal(result.query_indices, np.flatnonzero(keep))
    np.testing.assert_allclose(result.weights, expected / expected.sum())
    assert result.effective_count == pytest.approx(expected.sum() ** 2 / np.dot(expected, expected))
    assert float(result.mean) == pytest.approx(np.average(r[keep], weights=expected))
    assert float(result.radius) == pytest.approx(r[keep][np.searchsorted(np.cumsum(expected), 0.83 * expected.sum())])
    assert result.growth_status == "incomplete_history" and np.isnan(result.gamma)
    zero = splashback_radius(events, 7, dynamical_time_gyr=4, weights=weights * 0)
    assert zero.count == 0 and np.isnan(zero.weighted_time_gyr)


def test_crossing_time_from_enclosed_mass_and_growth_do_not_bridge_a_gap():
    events, _ = _cells()
    t_dyn = 3.5
    mass = 4 * 10**3 / units.G.in_units("kpc^3 Gyr^-2 Msol^-1") / t_dyn**2
    scales = {i: np.exp(0.04 * (t - 7)) for i, t in CLOCK.items()}
    masses = {i: SimArray(mass * a**-0.8, "Msol") for i, a in scales.items()}
    out = splashback_radius(events, 7, masses_msol=masses, scale_factors=scales)
    assert out.dynamical_time_gyr == pytest.approx(t_dyn)
    assert out.gamma == pytest.approx(-0.8)
    interrupted = replace(events, frame_reasons=events.frame_reasons[:5] + ("snapshot_gap",) + events.frame_reasons[6:])
    assert (
        splashback_radius(interrupted, 7, masses_msol=masses, scale_factors=scales).growth_status
        == "incomplete_history"
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"min_time_weight": -1},
        {"min_effective": 0},
        {"weights": [0, 1]},
        {"weights": np.full(117, -1)},
        {"percentile": True},
        {"percentile": np.nan},
        {"resamples": 1},
        {"seed": -1},
        {"smoothing": 0},
        {"directions": [[1, 0, 0], [1, 0, 0]]},
        {"directions": [[0, 0, 0]]},
        {"scale_factors": {7: 1}},
    ],
)
def test_invalid_weight_geometry_and_time_requests_fail(wrong):
    events, _ = _cells()
    with pytest.raises(ValueError):
        splashback_radius(events, 7, dynamical_time_gyr=5, **wrong)


def test_recent_growth_includes_a_start_at_the_first_recorded_age():
    events, _ = _cells()
    t = np.arange(1, len(CLOCK) + 1) / 10
    events = replace(events, times_gyr=t)
    scales = dict(enumerate(np.exp(0.1 * t)))
    masses = {s: 1e11 * a**1.3 for s, a in scales.items()}
    result = splashback_radius(events, 5, dynamical_time_gyr=0.5, masses_msol=masses, scale_factors=scales)
    assert result.growth_status == "ok"
    assert result.gamma == pytest.approx(1.3)


def test_a_future_gap_can_clip_confirmation_while_leaving_the_growth_history_intact():
    events, _ = _cells()
    reasons = list(events.frame_reasons)
    reasons[9] = "time_gap"
    result = splashback_radius(replace(events, frame_reasons=tuple(reasons)), 6, dynamical_time_gyr=2)
    assert "time_window_clipped" in result.warnings
    assert "incomplete_history" not in result.warnings


def test_the_temporal_boundary_is_inclusive_at_floating_point_precision():
    events, _ = _cells()
    # The difference 10.3 - 10 rounds just above the nominal 0.3 Gyr.
    ages = np.full(len(events.ids), 10.3)
    ages[0] += 1e-7
    events = replace(events, apocentre_time=SimArray(ages, "Gyr"))
    result = splashback_radius(events, 10, dynamical_time_gyr=0.5, min_time_weight=0)
    assert result.count == len(ages) - 1 and result.status == "ok"


def test_unequal_sky_coverage_and_cell_specific_failure_reasons():
    events, axes = _cells()
    axes = np.vstack((axes, np.ones(3) / np.sqrt(3)))
    sample = splashback_radius(
        events, 7, dynamical_time_gyr=4, directions=axes, min_effective=12, min_time_weight=15, resamples=32, seed=5
    )
    assert sample.min_effective == 12 and sample.min_time_weight == 15
    assert sample.resamples == 32 and sample.seed == 5
    assert sample.sector_status[0] == "weak_time_support"
    assert sample.sector_status[1] == "ok"
    assert sample.sector_status[-1] == "insufficient_events"
    # Estimate the areas independently with equal-area samples, avoiding the poles.
    i = np.arange(60000)
    z = (i + 0.5) / 30000 - 1
    theta = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z**2)
    points = np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)
    solid_angles = np.bincount(np.argmax(points @ axes.T, axis=1)) * 4 * np.pi / len(points)
    np.testing.assert_allclose(sample.solid_angles, solid_angles, atol=0.005)


def test_repeated_ids_do_not_reorder_an_unsorted_weighted_sample():
    ids = [2**64 - 1, 10, 2, 7, 6, 1, 23, 16, 18, 99, 8, 0]
    factors = np.linspace(0.95, 1.15, len(ids))
    weights = np.linspace(2, 1, len(ids))

    def measure(query, scale, weight):
        events = splashback_events(_tracks(ORBIT[:, None] * scale, ids=tuple(query)), 10, times_gyr=CLOCK)
        return splashback_radius(events, 7, dynamical_time_gyr=3, weights=weight, resamples=60, seed=32)

    unique = measure(ids, factors, weights)
    repeated = measure([*ids, ids[0]], np.r_[factors, factors[0]], np.r_[weights, 1e8])
    np.testing.assert_array_equal(repeated.query_indices, unique.query_indices)
    np.testing.assert_allclose(repeated.interval, unique.interval)
    np.testing.assert_allclose(repeated.mean_interval, unique.mean_interval)
    np.testing.assert_allclose(repeated.weights, unique.weights)


def test_smoothing_does_not_extend_confirmed_events_across_a_branch_interruption():
    radii = np.repeat(np.r_[ORBIT, -3][:, None], 48, axis=1)
    events = splashback_events(_tracks(radii, missing=(10,)), 10, times_gyr={**CLOCK, 11: 11})
    assert np.isfinite(events.apocentre_radius).all()
    assert events.masks(11)["orbiting"].all()
    options = {"dynamical_time_gyr": 15, "directions": [[-1, 0, 0]]}
    before = splashback_radius(events, 9, **options)
    assert before.status == "ok" and before.count == 48
    after = splashback_radius(events, 11, **options)
    assert "incomplete_history" in after.warnings
    assert after.status == "insufficient_events" and after.count == 0
    assert np.isnan(after.radius) and np.isnan(after.sector_radius).all()
    assert after.time_weight == 0 and np.isnan(after.weighted_time_gyr)


def test_direction_tie_uses_orientation_independently_of_unit_roundoff():
    direction = np.array([[1, 1, 0]]) / np.sqrt(2)
    events = splashback_events(_tracks(ORBIT, axes=-direction), 10, times_gyr=CLOCK)
    grid = np.array([[1 - 6e-8, 0, 0], [0, 1, 0]])
    result = splashback_radius(events, 7, dynamical_time_gyr=4, min_effective=1, directions=grid)
    assert result.sector_count.tolist() == [1, 0]
    np.testing.assert_allclose(result.directions, np.eye(3)[:2], rtol=0, atol=1e-14)
    assert grid[0, 0] == 1 - 6e-8
