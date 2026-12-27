"""Controlled first orbits, censoring, particle masks and time-local statistics."""

import numpy as np
import pynbody
import pytest
import test_assembly
from pynbody.array import SimArray

from pynbodyext.properties import ParticleSample, particle_trajectories, splashback_events, splashback_radius

branch_table = test_assembly.branch_table


def _tracks(radii, *, axes=None, centers=None, box=None, missing=(), ids=None, snaps=None, absent=None):
    r = np.asarray(radii, dtype=float)
    if r.ndim == 1:
        r = r[:, None]
    n = r.shape[1]
    ids = tuple(range(n)) if ids is None else ids
    if axes is None:
        axes = np.tile([1, 0, 0], (n, 1))
    frames = {}
    for i, snap in enumerate(range(len(r)) if snaps is None else snaps):
        if i in missing:
            frames[snap] = None
            continue
        xyz = r[i, :, None] * axes
        if centers is not None:
            xyz = xyz + centers[snap]
        if box is not None:
            xyz = xyz % box[snap]
        present = np.ones(n, dtype=bool)
        if absent is not None and i == absent[0]:
            present[absent[1]] = False
        frames[snap] = {
            "ids": ids,
            "id_field": "iord",
            "present": present,
            "position": SimArray(xyz * 1000, "pc"),
            "velocity": SimArray(np.zeros_like(xyz), "km s^-1"),
            "fields": {},
        }
    return particle_trajectories(frames)


TIME = np.array([0, 1, 2, 3, 4.1, 5, 6, 7, 8.1, 9, 10], dtype=float)
CLOCK = dict(enumerate(TIME))
ORBIT = np.where(TIME <= 4.1, 1 + 1.25 * (TIME - 3.25) ** 2, -(12 - 0.75 * (TIME - 7.25) ** 2))


def test_physical_turning_points_across_an_evolving_periodic_seam():
    centers = {i: np.array([98 + 3 * i, 22 - i, 1.5 * i]) for i in CLOCK}
    boxes = {i: 100 + i for i in CLOCK}
    tracks = _tracks(ORBIT, centers=centers, box=boxes, ids=(2**64 - 1,))
    tracks.position.convert_units("pc")
    before = tracks.position.copy()
    events = splashback_events(
        tracks,
        {i: 9.8 + 0.1 * i for i in CLOCK},
        times_gyr=CLOCK,
        centers_kpc={i: SimArray(c * 1000, "pc") for i, c in centers.items()},
        boxsize_kpc=boxes,
        coverage_kpc=20,
        max_step_gyr=1.2,
    )
    assert events.ids == tracks.ids and events.reasons.tolist() == [None]
    assert events.entry_bracket.tolist() == [[0, 1]]
    assert events.pericentre_bracket.tolist() == [[2, 4]]
    assert events.apocentre_bracket.tolist() == [[6, 8]]
    assert float(events.pericentre_time.in_units("Gyr")[0]) == pytest.approx(3.25)
    assert float(events.apocentre_time[0]) == pytest.approx(7.25)
    assert float(events.pericentre_radius[0]) == pytest.approx(1)
    assert float(events.apocentre_radius.in_units("pc")[0]) == pytest.approx(12000)
    np.testing.assert_allclose(events.direction[0], [-1, 0, 0], atol=1e-12)
    assert events.masks(2)["first_infall"][0]
    assert events.masks(4)["orbiting"][0] and events.masks(10)["orbiting"][0]
    masks = events.masks(7, ids=[2**64 - 1, 42, 2**64 - 1])
    assert masks["orbiting"].tolist() == [True, False, True]
    assert masks["unknown"].tolist() == [False, True, False]
    np.testing.assert_array_equal(tracks.position, before)


def test_sampled_positions_are_physical_and_first_apo_is_never_replaced_by_a_later_turn():
    history = {}
    for i, x in enumerate(np.r_[ORBIT, -2, 6, 15, 18, 17, 12]):
        sim = pynbody.new(dm=1)
        sim.properties.update(a=0.25 + i * 0.03, h=0.73)
        sim["pos"] = SimArray([[x * 0.73 / sim.properties["a"], 0, 0]], "kpc a h^-1")
        sim["vel"] = SimArray([[123, 0, 0]], "km s^-1")
        sim["iord"] = np.array([2**63 + 1], dtype=np.uint64)
        history[i] = ParticleSample([2**63 + 1])(sim.dm)
    events = splashback_events(particle_trajectories(history), 10, times_gyr={**CLOCK, **{i: i for i in range(11, 17)}})
    assert float(events.apocentre_radius[0]) == pytest.approx(12)
    assert events.masks(16)["orbiting"][0]


def test_missing_particle_gap_and_partial_orbits_have_distinct_outcomes():
    r = np.column_stack([ORBIT, ORBIT, ORBIT, abs(ORBIT), np.linspace(15, 5, len(TIME)), ORBIT])
    r[0, 2] = 8
    tracks = _tracks(r, absent=(6, 1))
    events = splashback_events(tracks, 10, times_gyr=CLOCK)
    assert events.reasons.tolist() == [None, "particle_missing", "left_censored", "angular_veto", "no_pericentre", None]
    assert events.masks(6)["missing"].tolist() == [False, True, False, False, False, False]
    assert events.masks(9)["orbiting"][1]  # pericentre established before loss
    assert events.masks(9)["unknown"][2] and events.masks(9)["unknown"][3]
    assert events.masks(9)["first_infall"][4]
    assert np.isnan(events.apocentre_radius[1:5]).all()
    for snap in CLOCK:
        masks = events.masks(snap)
        np.testing.assert_array_equal(sum(mask.astype(int) for mask in masks.values()), np.ones(6))
    incomplete = splashback_events(
        _tracks(ORBIT, missing=(2,)), 10, times_gyr={i: t for i, t in CLOCK.items() if i != 2}
    )
    assert incomplete.reasons[0] == "missing" and np.isnan(incomplete.pericentre_time[0])
    assert incomplete.masks(7)["unknown"][0]


def test_receipts_and_cell_reasons_from_a_detached_branch(branch_table):
    tracks = particle_trajectories(branch_table, "sample")
    events = splashback_events(tracks, 1, times_gyr=test_assembly.TIMES)
    assert events.refs == tracks.refs and all(ref is not None for ref in events.refs)
    gap = branch_table.where(lambda row: row.object != branch_table.objects[-1])
    missing = splashback_events(particle_trajectories(gap, "sample"), 10, times_gyr=test_assembly.TIMES)
    assert missing.frame_reasons[0] == "filtered_out" and missing.reasons[0] == "filtered_out"


@pytest.mark.parametrize(
    "reason, options",
    [("time_gap", {"max_step_gyr": 0.9}), ("outside_coverage", {"coverage_kpc": 11}), ("snapshot_gap", {})],
)
def test_coverage_losses_never_bridge_to_a_later_cycle(reason, options):
    snaps = np.arange(len(TIME))
    if reason == "snapshot_gap":
        snaps[3:] += 1
    events = splashback_events(
        _tracks(ORBIT, snaps=snaps), 10, times_gyr=dict(zip(snaps, TIME, strict=True)), **options
    )
    assert events.reasons[0] == reason and np.isnan(events.apocentre_radius[0])


def test_boundary_sweep_and_two_sample_history_are_not_orbits():
    growth = splashback_events(_tracks(np.arange(5) + 9), {i: 8 + 2 * i for i in range(5)}, times_gyr=CLOCK)
    assert growth.reasons[0] == "boundary_sweep" and not growth.masks(3)["first_infall"][0]
    short = splashback_events(_tracks(ORBIT[:2]), 10, times_gyr=CLOCK)
    assert short.reasons[0] == "no_pericentre"
    assert np.isnan(short.apocentre_time[0])
    result = splashback_radius(short, 1, dynamical_time_gyr=3)
    assert result.status == "insufficient_events" and np.isnan(result.radius)


def test_time_local_directional_statistics_deduplicate_queries_and_measure_recent_growth():
    n = 32
    factor = np.r_[np.linspace(0.9, 1, n), np.linspace(1.1, 1.2, n), 0.9]
    axes = np.tile([1, 0, 0], (len(factor), 1))
    axes[n:-1] *= -1
    tracks = _tracks(ORBIT[:, None] * factor, axes=axes, ids=(*range(2 * n), 0))
    events = splashback_events(tracks, 10, times_gyr=CLOCK)
    scales = {i: np.exp((t - 10) * 0.05) for i, t in CLOCK.items()}
    settings = {
        "dynamical_time_gyr": 4.5,
        "masses_msol": {i: 1e12 * a**2.3 for i, a in scales.items()},
        "scale_factors": scales,
        "percentile": 50,
        "directions": [[-1, 0, 0], [1, 0, 0], [0, 1, 0]],
        "min_effective": 5,
        "resamples": 80,
        "seed": 12,
    }
    result = splashback_radius(events, 7, **settings)
    assert result.status == "ok" and result.count == 64 and result.effective_count == pytest.approx(64)
    assert result.gamma == pytest.approx(2.3) and result.growth_status == "ok"
    assert float(result.mean.in_units("kpc")) == pytest.approx(12.6)
    assert result.sector_count.tolist() == [n, n, 0]
    np.testing.assert_allclose(result.sector_radius[:2], [11.4, 13.8], atol=0.03)
    assert np.isnan(result.sector_radius[2])
    assert result.interval[1] > result.interval[0]
    np.testing.assert_allclose(result.interval, splashback_radius(events, 7, **settings).interval)
    assert result.interval[1] - result.interval[0] < result.spread[1] - result.spread[0]
    earlier = splashback_radius(events, 2, **settings)
    assert earlier.count == 0 and earlier.growth_status == "incomplete_history"
    assert np.isnan(earlier.gamma)
    late = splashback_radius(events, 9, **settings)
    assert "time_window_clipped" in late.warnings


@pytest.mark.parametrize(
    "kwargs",
    [
        {"boxsize_kpc": 20},
        {"centers_kpc": {0: [0, 0]}},
        {"max_step_gyr": -1},
        {"max_pericentre_cos": 2},
        {"min_excursion": -1},
        {"max_snapshot_gap": True},
    ],
)
def test_invalid_dynamical_settings(kwargs):
    with pytest.raises(ValueError):
        splashback_events(_tracks(ORBIT), 10, times_gyr=CLOCK, **kwargs)


def test_cadence_limit_uses_the_precision_of_the_absolute_clock():
    clock = dict(enumerate(10 + np.arange(len(ORBIT)) / 10))
    tracks = _tracks(ORBIT)
    regular = splashback_events(tracks, 10, times_gyr=clock, max_step_gyr=0.1)
    assert set(regular.frame_reasons) == {None}
    assert regular.reasons[0] is None
    clock[5] += 1e-8
    late = splashback_events(tracks, 10, times_gyr=clock, max_step_gyr=0.1)
    assert late.frame_reasons[5] == "time_gap" and late.reasons[0] == "time_gap"


def test_tied_samples_and_an_ambiguous_first_reversal_have_different_evidence():
    tied = _tracks([15, 12, 6, -2, -2, -5, -9, -12, -12, -10, -8])
    times = dict(enumerate(range(12)))
    events = splashback_events(tied, 10, times_gyr=times)
    assert events.pericentre_time[0] == 3.5 and events.apocentre_time[0] == 7.5
    assert events.pericentre_sampled[0] and events.apocentre_sampled[0]
    assert events.pericentre_bracket.tolist() == [[2, 5]]
    assert events.apocentre_bracket.tolist() == [[6, 9]]
    assert events.masks(3)["first_infall"][0] and events.masks(4)["orbiting"][0]
    ambiguous = _tracks([15, 12, 6, 4, 5, 4, -2, -5, -9, -12, -10, -8])
    result = splashback_events(ambiguous, 10, times_gyr=times)
    assert result.reasons[0] == "unresolved_pericentre"
    assert np.isnan(result.apocentre_time[0]) and result.masks(9)["unknown"][0]


def test_a_partial_selection_reports_the_censored_population():
    values = np.column_stack([ORBIT, ORBIT, ORBIT])
    values[0, 1] = 5
    events = splashback_events(_tracks(values, absent=(7, 2)), 10, times_gyr=CLOCK)
    result = splashback_radius(events, 7, dynamical_time_gyr=4, min_effective=1, min_time_weight=0)
    assert result.status == "ok" and result.count == 1
    assert {"left_censored", "interrupted_tracks"} <= set(result.warnings)
    assert events.masks(7, ids=[2, 1, 0, 5])["missing"].tolist() == [True, False, False, False]


@pytest.mark.parametrize("left,right,inside", [(12.01, 11.55, False), (11.97, 12.5, True)])
def test_usable_radius_is_checked_at_the_interpolated_apocentre(left, right, inside):
    # The sampled radii lie inside both limits. The peak lies between outputs.
    coverage = {**dict.fromkeys(CLOCK, 20), 7: left, 8: right}
    limit = np.interp(7.25, TIME, list(coverage.values()))
    assert (limit >= 12) == inside
    events = splashback_events(_tracks(ORBIT), 10, times_gyr=CLOCK, coverage_kpc=coverage)
    if inside:
        assert events.reasons[0] is None
        assert float(events.apocentre_radius[0]) == pytest.approx(12)
    else:
        assert events.reasons[0] == "outside_coverage"
        assert np.isnan(events.apocentre_radius[0]) and np.isnan(events.direction[0]).all()
        assert events.masks(8)["orbiting"][0]


@pytest.mark.parametrize("length,unit", [(23.71, "pc"), (31.27, "Mpc")])
def test_half_a_box_is_ambiguous_in_the_native_position_units(length, unit):
    tracks = _tracks([length / 2, 11, 7, 1, -4, -8, -11, -9, -7])
    tracks.position.convert_units(unit)
    tracks.position[0, 0, 0] = length * SimArray(1.0, "kpc").in_units(unit) / 2
    events = splashback_events(tracks, 10, times_gyr=CLOCK, boxsize_kpc=length)
    assert events.reasons[0] == "outside_coverage"
    assert events.masks(2)["unknown"][0] and np.isnan(events.apocentre_radius[0])


def test_velocity_confirmation_rejects_an_additional_reversal_next_to_a_stationary_sample():
    tracks = _tracks(np.tile(ORBIT[:, None], 3))
    tracks.velocity.convert_units("kpc Gyr^-1")
    speed = np.tile(np.array([-1, -1, -1, 0, 1, 1, 1, 0, -1, -1, -1.0])[:, None], 3)
    # Either extreme derivative bends r^2 down below the proposed minimum.
    speed[4, 1] = 6
    speed[2, 2] = -20
    tracks.velocity[:, :, 0] = np.sign(ORBIT[:, None]) * speed
    events = splashback_events(tracks, 10, times_gyr=CLOCK, velocity_frame="proper")
    assert events.reasons.tolist() == [None, "pericentre_velocity_conflict", "pericentre_velocity_conflict"]
    assert float(events.pericentre_time[0]) == pytest.approx(3)
    assert np.isnan(events.pericentre_radius[1:]).all() and np.isnan(events.apocentre_time[1:]).all()


def test_outward_velocity_is_not_evidence_of_first_infall():
    tracks = _tracks([18, 15, 13, 11, 9, 8])
    tracks.velocity[:, 0, 0] = 1
    events = splashback_events(tracks, 10, times_gyr=CLOCK, velocity_frame="proper")
    assert events.masks(2)["unknown"][0] and events.masks(5)["unknown"][0]


@pytest.mark.parametrize("tied", [False, True])
def test_an_earlier_wide_passage_makes_a_later_first_orbit_ambiguous(tied):
    wide = [18, 15, 12, *([-12] if tied else []), -14, -17, -13, -9, -4, 2, 7, 9, 13, 10, 7]
    jitter = [abs(x) if i < 8 + tied else -abs(x) for i, x in enumerate(wide)]
    times = dict(enumerate(range(len(wide))))
    events = splashback_events(_tracks(np.column_stack([wide, jitter])), 10, times_gyr=times)
    # The same radial excursion without angular progress is inconclusive
    # on its own. A clear exterior pass prevents assigning a later first.
    assert events.reasons.tolist() == ["prior_reversal", None]
    assert events.masks(1)["first_infall"].all()
    assert events.masks(6 + tied)["unknown"].tolist() == [True, False]
    assert events.masks(10 + tied)["orbiting"].tolist() == [False, True]
    assert np.isnan(events.apocentre_radius[0]) and np.isfinite(events.apocentre_radius[1])


def test_a_velocity_reversal_on_an_earlier_leg_cannot_be_skipped():
    x = [17, 12, 8, 7, 6, 5, 4, 3, 2, -1, -5, -6, -7, -8, -9, -10, -9, -6]
    tracks = _tracks(np.tile(np.asarray(x)[:, None], 3))
    tracks.velocity.convert_units("kpc Gyr^-1")
    speed = np.tile(np.array([-1.0] * 9 + [0] + [1] * 5 + [0, -1, -1])[:, None], 3)
    speed[3:5, 1] = 1
    # Keep both outgoing confirmations of the pericentre (10 and 11)
    # intact so the third track isolates a conflict on the apocentre leg.
    speed[12:14, 2] = -1
    tracks.velocity[:, :, 0] = np.sign(x)[:, None] * speed
    events = splashback_events(tracks, 10, times_gyr=dict(enumerate(range(len(x)))), velocity_frame="proper")
    assert events.reasons.tolist() == [None, "pericentre_velocity_conflict", "apocentre_velocity_conflict"]
    assert events.masks(6)["first_infall"].tolist() == [True, False, True]
    assert events.masks(14)["orbiting"].tolist() == [True, False, True]
    assert np.isnan(events.apocentre_radius[1:]).all()


def test_a_tied_minimum_requires_the_reversal_between_the_equal_samples():
    x = [17, 12, 8, 4, 2, -1, -1, -5, -8, -10, -9, -6]
    tracks = _tracks(np.tile(np.asarray(x)[:, None], 2))
    tracks.velocity.convert_units("kpc Gyr^-1")
    speed = np.tile(np.array([-1.0] * 6 + [1] * 3 + [0, -1, -1])[:, None], 2)
    speed[5, 1] = 1
    tracks.velocity[:, :, 0] = np.sign(x)[:, None] * speed
    events = splashback_events(tracks, 10, times_gyr=dict(enumerate(range(len(x)))), velocity_frame="proper")
    assert events.reasons.tolist() == [None, "pericentre_velocity_conflict"]
    assert float(events.pericentre_time[0]) == pytest.approx(5.5)
    assert np.isnan(events.pericentre_time[1])


@pytest.mark.parametrize("length,unit", [(32.01, "pc"), (23.12, "Mpc")])
def test_one_native_step_inside_half_a_box_still_has_a_unique_image(length, unit):
    tracks = _tracks([length / 2, 11, 7, 1, -4, -8, -11, -9, -7])
    tracks.position.convert_units(unit)
    half = length * float(SimArray(1.0, "kpc").in_units(unit)) / 2
    tracks.position[0, 0, 0] = np.nextafter(half, 0)
    events = splashback_events(tracks, 10, times_gyr=CLOCK, boxsize_kpc=length)
    assert events.reasons[0] is None and np.isfinite(events.apocentre_radius[0])


def test_angular_progress_includes_the_threshold_and_preserves_physical_cosines():
    tracks = _tracks(np.tile(abs(ORBIT)[:, None], 3))
    theta = np.deg2rad([59.999, 60, 60.001])
    axes = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(3)])
    tracks.position[3:] = abs(ORBIT[3:, None, None]) * axes
    events = splashback_events(tracks, 10, times_gyr=CLOCK)
    assert events.reasons.tolist() == ["angular_veto", None, None]
    axes = np.random.default_rng(0).normal(size=(50, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    tracks = _tracks(np.tile(ORBIT[:, None], len(axes)), axes=axes)
    events = splashback_events(tracks, 10, times_gyr=CLOCK, max_pericentre_cos=-1)
    assert all(reason is None for reason in events.reasons)
    assert np.all(np.abs(events.pericentre_cos) <= 1)
