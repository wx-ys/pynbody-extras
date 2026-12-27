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


@pytest.mark.parametrize("gap", ["snapshot_gap", "time_gap"])
def test_growth_can_start_at_the_first_measured_output_after_a_break(gap):
    snaps = [0, 1, 5, 6, 7, 8]
    events = splashback_events(
        _tracks(ORBIT[:6], snaps=snaps),
        10,
        times_gyr=dict(zip(snaps, snaps, strict=True)),
        max_snapshot_gap=1 if gap == "snapshot_gap" else None,
        max_step_gyr=1,
    )
    assert events.frame_reasons[2] == gap
    scales = {s: np.exp(0.02 * (s - 8)) for s in snaps}
    masses = {s: 1e12 * a**2 for s, a in scales.items()}
    for duration in (1.5, 2):
        result = splashback_radius(events, 7, dynamical_time_gyr=duration, masses_msol=masses, scale_factors=scales)
        assert result.growth_status == "ok" and result.gamma == pytest.approx(2)
        assert result.status == "insufficient_events" and "incomplete_history" in result.warnings
    crosses = splashback_radius(events, 7, dynamical_time_gyr=2.1, masses_msol=masses, scale_factors=scales)
    assert crosses.growth_status == "incomplete_history" and np.isnan(crosses.gamma)


@pytest.mark.parametrize("weights,percentile", [([1, 3], 25), ([1, 9], 10), ([3, 7], 30)])
def test_exact_cdf_jump_selects_the_lowest_radius_reaching_the_requested_weight(weights, percentile):
    events = splashback_events(_tracks(ORBIT[:, None] * [1, 1.1]), 10, times_gyr=CLOCK)
    events = replace(events, apocentre_time=SimArray([7.0, 7.0], "Gyr"))
    result = splashback_radius(
        events,
        7,
        dynamical_time_gyr=4,
        min_effective=1,
        weights=weights,
        percentile=percentile,
        directions=[[-1, 0, 0]],
    )
    assert float(result.radius) == pytest.approx(12)
    assert float(result.sector_radius[0]) == pytest.approx(12)


def test_a_dominant_weight_does_not_erase_the_opposite_cell_or_its_bootstrap():
    axes = np.array([[1, 0, 0], [-1, 0, 0]])
    events = splashback_events(_tracks(ORBIT[:, None] * [1, 1.1], axes=-axes), 10, times_gyr=CLOCK)
    result = splashback_radius(
        events,
        7,
        dynamical_time_gyr=4,
        min_effective=1,
        min_time_weight=0,
        weights=[1e-250, 1e250],
        percentile=0,
        directions=axes,
        resamples=100,
        seed=7,
    )
    assert result.count == 2 and result.sector_count.tolist() == [1, 1]
    assert float(result.radius) == pytest.approx(12)
    np.testing.assert_allclose(result.sector_radius, [12, 13.2])
    np.testing.assert_allclose(result.sector_interval, [[12, 12], [13.2, 13.2]])
    np.testing.assert_allclose(result.mean_interval, [12, 13.2])


def test_a_populated_but_displaced_time_window_reports_the_effective_epoch():
    events, _ = _cells()
    # At output 6, all 117 events are inside three widths but more
    # than one width late. A high count does not remove the time bias.
    late = splashback_radius(events, 6, dynamical_time_gyr=4)
    assert late.status == "ok" and late.count == 117
    assert late.weighted_time_gyr - late.time_gyr > late.sigma_gyr
    assert "event_time_offset" in late.warnings
    nearby = splashback_radius(events, 7, dynamical_time_gyr=4)
    assert "event_time_offset" not in nearby.warnings


def test_other_directions_and_zero_weights_cannot_move_a_sector_cdf_jump():
    axes = np.array([[-1, 0, 0], [1, 0, 0]])
    tracks = _tracks(ORBIT[:, None] * [1, 1.1, 1.2], axes=-axes[[0, 0, 1]])
    events = splashback_events(tracks, 10, times_gyr=CLOCK)
    # The first two events share an age. Their conditional 25th percentile
    # is exactly the first radius even when the other cell has a different age.
    events = replace(events, apocentre_time=SimArray([7.5, 7.5, 7.0], "Gyr"))
    for other in (0, 1):
        result = splashback_radius(
            events, 7, dynamical_time_gyr=4, min_effective=1, weights=[1, 3, other], percentile=25, directions=axes
        )
        assert float(result.sector_radius[0]) == pytest.approx(12)
        if not other:
            assert float(result.radius) == pytest.approx(12)


def test_rescaling_tiny_particle_weights_preserves_support_and_bootstrap():
    events = splashback_events(_tracks(ORBIT[:, None] * [1, 1.1]), 10, times_gyr=CLOCK)
    events = replace(events, apocentre_time=SimArray([6.0, 5.8], "Gyr"))
    tiny = np.nextafter(0.0, 1.0)
    settings = {"dynamical_time_gyr": 4, "min_effective": 1, "min_time_weight": 0, "resamples": 60}
    regular = splashback_radius(events, 7, weights=[1, 2], **settings)
    extreme = splashback_radius(events, 7, weights=[tiny, 2 * tiny], **settings)
    assert regular.count == extreme.count == 2
    np.testing.assert_allclose(extreme.weights, regular.weights)
    np.testing.assert_allclose(extreme.mean_interval, regular.mean_interval)
