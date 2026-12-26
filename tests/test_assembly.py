"""Intervals inferred from detached mass and particle histories."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.properties import (
    CenPos,
    ParamSum,
    ParticleSample,
    assembly_history,
    first_infall,
    particle_trajectories,
)

TIMES = {1: 0.1, 2: 0.35, 3: 0.8, 4: 0.9, 5: 1.1}


@pytest.fixture(scope="module")
def branch_table(tmp_path_factory):
    # M = 1, 3, 6, 6, 1 Msol in chronological order. Peak precedes stripping.
    def load_with_ids(path):
        sim = pynbody.load(path)
        sim["iord"] = np.arange(len(sim))
        sim["thermal"] = SimArray(np.full(len(sim), 2500.0), "K")
        return sim

    folder = tmp_path_factory.mktemp("assembly")
    # Only the exported study survives. Opt out of file journal comparisons.
    with Database("sqlite://", journal_mode=None) as db:
        cats = {}
        for snap, count in enumerate([1, 2, 3, 3, 1], 1):
            sim = write_snapshot(folder / f"snap_{snap}")
            sim["grp"] = np.zeros(len(sim), dtype=int)
            inp = db.register(sim, simulation="box", snapshot=str(snap))
            cats[snap] = db.register_catalogue(inp, HaloNumberCatalogue(sim, array="grp"), name="groups")
            cats[snap].halos[0].subhalos.register(10 + snap, particles=sim[:count])
        links = {
            "SnapNum": [5, 4, 3, 2, 1],
            "SubfindID": [15, 14, 13, 12, 11],
            "SubhaloID": [40, 33, 3, 44, 12],
            "DescendantID": [-1, 40, 33, 3, 44],
            "FirstProgenitorID": [33, 3, 44, 12, -1],
            "NextProgenitorID": [-1] * 5,
        }
        tree = db.import_sublink(links, name="galaxy", revision="1", root=(5, 15), catalogues=cats)
        db.bind_loader("default", load_with_ids)
        mass = ParamSum("mass")
        calculations = {"M": mass, "pos": CenPos("com"), "negative": mass * -1, "zero": mass * 0}
        calculations["sample"] = ParticleSample([0], fields={"thermal": "K"})
        tree.study(calculations=calculations).run().save(folder / "table.json")
    return StudyTable.load(folder / "table.json")


def test_assembly_uses_observed_peak_and_preserves_original_receipts(branch_table):
    result = assembly_history(branch_table, "M", times_gyr=TIMES, at_peak=("pos",))
    assert result.peak == (3, 13) and result.peak_time_gyr == 0.8
    assert float(result.peak_mass.in_units("Msol")) == 6
    assert result.peak_ref == branch_table.timeline.cell(result.peak, "M").ref
    assert result.peak_ref is not None and result.coverage_reason is None
    pos = result.at_peak["pos"]
    assert pos.ref == branch_table.timeline.cell(result.peak, "pos").ref
    np.testing.assert_allclose(pos.value.in_units("kpc"), [4, 5, 6])
    event = result.assembly
    assert event.reason is None and event.snapshots == (1, 2)
    assert event.bounds_gyr == (0.1, 0.35)
    assert event.refs == tuple(branch_table.timeline.cell((s, 10 + s), "M").ref for s in (1, 2))
    full = assembly_history(branch_table, "M", times_gyr=TIMES, fraction=1)
    assert full.assembly.snapshots == (2, 3)
    early = assembly_history(branch_table, "M", times_gyr=TIMES, fraction=0.1)
    assert early.assembly.reason == "left_censored"
    assert early.assembly.bounds_gyr == (None, 0.1)


def test_assembly_reports_earlier_gap_even_when_later_pair_looks_valid(branch_table):
    gap = branch_table.where(lambda row: row.object != branch_table.objects[-1])
    partial = assembly_history(gap, "M", times_gyr=TIMES, fraction=1)
    assert partial.peak == (3, 13)
    assert partial.assembly.reason == partial.coverage_reason == "filtered_out"
    assert partial.assembly.bounds_gyr == (None, 0.8)
    assert partial.assembly.snapshots == (None, 3)
    late = branch_table.where(lambda row: row.object != branch_table.objects[0])
    result = assembly_history(late, "M", times_gyr=TIMES)
    assert result.assembly.reason is None and result.coverage_reason == "filtered_out"


def test_infall_keeps_original_particle_receipts_after_detachment(branch_table):
    observed = particle_trajectories(branch_table, "sample")
    radii = {1: 2, 2: 3, 3: 6, 4: 20, 5: 30}
    (event,) = first_infall(observed, radii, times_gyr=TIMES, temperature_field="thermal")
    assert event.outer.snapshots == (1, 2)
    assert event.inner.snapshots == (3, 4)
    assert event.outer.refs == observed.refs[:2] and event.inner.refs == observed.refs[2:4]
    assert event.tmax_ref == branch_table.timeline.cell((1, 11), "sample").ref
    assert event.tmax_ref is not None and event.tmax_k == 2500


def test_unavailable_masses_have_no_assembly_epoch(branch_table):
    empty = branch_table.where(lambda row: False)
    failed = assembly_history(empty, "M", times_gyr=TIMES)
    assert failed.peak is failed.peak_mass is None
    assert failed.assembly.reason == "filtered_out"
    zero = assembly_history(branch_table, "zero", times_gyr=TIMES)
    assert zero.assembly.reason == "zero_peak"
    assert zero.assembly.bounds_gyr == (None, None)
    with pytest.raises(ValueError, match="negative"):
        assembly_history(branch_table, "negative", times_gyr=TIMES)
    with pytest.raises(ValueError, match="scalar"):
        assembly_history(branch_table, "pos", times_gyr=TIMES)
    with pytest.raises(KeyError):
        assembly_history(empty, "M", times_gyr=TIMES, at_peak=("missing",))


@pytest.mark.parametrize("fraction", [0, -1, 1.01, np.nan, True, np.inf, [0.5], SimArray(0.5, "kpc")])
def test_assembly_requires_dimensionless_fraction(branch_table, fraction):
    with pytest.raises(ValueError, match="fraction"):
        assembly_history(branch_table, "M", times_gyr=TIMES, fraction=fraction)


def tracks(radii, *, numbers=None):
    ids = np.array([2**64 - 1, 14, 2**64 - 1], dtype=np.uint64)
    sample = ParticleSample(ids, fields={"temp": "K", "sfr": "Msol yr^-1"})
    frames = {}
    numbers = numbers or list(TIMES)
    for j, (snap, radius) in enumerate(zip(numbers, radii, strict=True)):
        if radius is None:
            frames[snap] = None
            continue
        gas = pynbody.new(gas=2).gas
        gas["iord"] = np.array([0 if radius == "absent" else ids[0], 14], dtype=np.uint64)
        gas["pos"].units = "kpc"
        gas["vel"].units = "km s^-1"
        gas["pos"][0, 0] = 0 if radius == "absent" else radius
        gas["temp"] = SimArray([[100, 900, 300, 1e6, 2e6][j], 1.0], "1000 K")
        gas["sfr"] = SimArray([j == 1, 0], "Msol yr^-1")
        frames[snap] = sample(gas)
    return particle_trajectories(frames)


def test_first_infall_moving_boundary_delay_and_pre_entry_temperatures():
    history = tracks([10.0, 10.0, 10.0, 10.0, 10.0])
    history.position.convert_units("pc")
    history.fields["temp"].convert_units("1000 K")
    radii = {1: 9, 2: 10, 3: 11, 4: 20, 5: 21}
    result = first_infall(history, radii, times_gyr=TIMES, inner_fraction=0.5, temperature_field="temp")
    assert [(e.particle_id, e.query_index) for e in result] == [(2**64 - 1, 0), (14, 1), (2**64 - 1, 2)]
    event = result[0]
    assert event.outer.snapshots == (2, 3) and event.inner.snapshots == (4, 5)
    assert event.outer.bounds_gyr == (0.35, 0.8) and event.inner.bounds_gyr == (0.9, 1.1)
    assert event.delay_bounds_gyr == pytest.approx((0.1, 0.75))
    assert event.tmax_k == pytest.approx(9e5) and event.tmax_time_gyr == 0.35
    assert event.tmax_snapshot == 2 and result[2].tmax_snapshot == 2
    assert result[1].outer.reason == result[1].inner.reason == "left_censored"
    assert result[1].delay_bounds_gyr is result[1].tmax_k is None
    masked = first_infall(history, radii, times_gyr=TIMES, temperature_field="temp", sfr_field="sfr")[0]
    assert masked.tmax_snapshot == 1 and masked.tmax_k == pytest.approx(1e5)


def test_single_transition_through_both_surfaces_and_later_reentry():
    event = first_infall(tracks([10.0, 1.0, 30.0, 1.0, 5.0]), 10, times_gyr=TIMES)[0]
    assert event.outer.snapshots == event.inner.snapshots == (1, 2)
    assert event.delay_bounds_gyr == pytest.approx((0, 0.25))
    assert event.tmax_k is None


def test_near_boundary_and_large_positions_remain_distinguishable():
    below, above = np.nextafter(10.0, 0.0), np.nextafter(10.0, np.inf)
    history = tracks([1e200, above, 10.0, below, 0.0])
    with np.errstate(over="raise", invalid="raise"):
        event = first_infall(history, 10, times_gyr=TIMES)[0]
    assert event.outer.snapshots == (3, 4)
    assert event.inner.snapshots == (4, 5)


def test_thermal_history_excludes_star_formation_without_mutating_tracks():
    history = tracks([12.0, 11.0, 10.0, 1.0, 0.0])
    history.fields["sfr"][:] = 1.0
    before = history.fields["temp"].copy()
    event = first_infall(history, 10, times_gyr=TIMES, temperature_field="temp", sfr_field="sfr")[0]
    np.testing.assert_array_equal(history.fields["temp"], before)
    assert event.tmax_k is None and event.tmax_time_gyr is None
    history.fields["temp"][2, 0] = -1.0
    with pytest.raises(ValueError, match="temp"):
        first_infall(history, 10, times_gyr=TIMES, temperature_field="temp")


def test_no_crossing_and_no_visible_particles_are_distinct():
    outside = first_infall(tracks([10.0] * 5), 10, times_gyr=TIMES, temperature_field="temp")[0]
    assert outside.outer.reason == "right_censored"
    assert outside.outer.bounds_gyr == (1.1, None)
    assert outside.tmax_k is outside.delay_bounds_gyr is None
    missing = first_infall(tracks(["absent"] * 5), 10, times_gyr=TIMES)[0]
    assert missing.outer.reason == "particle_missing"
    assert missing.outer.bounds_gyr == (None, None)


@pytest.mark.parametrize(("value", "reason"), [(None, "missing"), ("absent", "particle_missing")])
def test_lost_track_cannot_identify_first_entry_or_prior_thermal_peak(value, reason):
    event = first_infall(tracks([10, value, 12, 3, 0]), 10, times_gyr=TIMES, temperature_field="temp")[0]
    assert event.outer.reason == event.inner.reason == reason
    assert event.outer.bounds_gyr == (None, 0.9)
    assert event.delay_bounds_gyr is event.tmax_k is None


def test_sparse_tracks_and_late_gap_censor_only_the_affected_transition():
    history = tracks([10, 5, 0, 1], numbers=[1, 2, 4, 5])
    event = first_infall(history, 10, times_gyr=TIMES)[0]
    assert event.outer.snapshots == (1, 2)
    assert event.inner.reason == "snapshot_gap" and event.delay_bounds_gyr is None
    accepted = first_infall(history, 10, times_gyr=TIMES, max_snapshot_gap=2)[0]
    assert accepted.inner.snapshots == (2, 4)
    assert accepted.delay_bounds_gyr == pytest.approx((0, 0.8))


@pytest.mark.parametrize(
    "times",
    [{1: 0}, {**TIMES, 3: 0.3}, {**TIMES, 2: True}, {**TIMES, 2: np.nan}, {**TIMES, 3: np.ma.array(0.8, mask=True)}],
)
def test_time_axis_must_be_finite_complete_and_increasing(branch_table, times):
    with pytest.raises(ValueError, match="times_gyr"):
        assembly_history(branch_table, "M", times_gyr=times)
    with pytest.raises(ValueError, match="times_gyr"):
        first_infall(tracks([10] * 5), 10, times_gyr=times)


@pytest.mark.parametrize(
    "opts",
    [
        {"radius_kpc": 0},
        {"radius_kpc": {1: 2}},
        {"radius_kpc": np.inf},
        {"radius_kpc": np.ma.array(2.0, mask=True)},
        {"radius_kpc": {**TIMES, 2: SimArray(5.0, "km s^-1")}},
        {"inner_fraction": 0},
        {"inner_fraction": np.ma.array(0.4, mask=True)},
        {"inner_fraction": 1},
        {"inner_fraction": True},
        {"max_snapshot_gap": False},
        {"sfr_field": "sfr"},
    ],
)
def test_invalid_aperture_or_options(opts):
    with pytest.raises(ValueError):
        first_infall(tracks([10] * 5), times_gyr=TIMES, **({"radius_kpc": 10} | opts))
