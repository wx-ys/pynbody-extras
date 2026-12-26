"""Physical-time selections on detached, irregularly sampled galaxy histories."""

from dataclasses import replace

import numpy as np
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import PropertyBase
from pynbodyext.properties import (
    ParamSum,
    SpinChange,
    event_windows,
    merger_changes,
    quenching_events,
    stack_events,
    threshold_crossings,
)

TIMES = dict(enumerate([0.1, 0.2, 0.4, 0.5, 0.65, 0.85, 1.1, 1.3, 1.6], 1))


@PropertyBase.dataclass
class Activity(PropertyBase):
    def calculate(self, sim, params=None):
        return SimArray([2.0, 0.5, 1.0, 0.0][len(sim) - 1], "Gyr^-1")


@PropertyBase.dataclass
class MemberCount(PropertyBase):
    def calculate(self, sim, params=None):
        return len(sim)


@pytest.fixture(scope="module")
def branches(tmp_path_factory):
    # sSFR is high, briefly low, high twice, low three times and high twice.
    # The final high state is exactly on the threshold.
    directory = tmp_path_factory.mktemp("windows")
    links = {
        "SnapNum": [*range(9, 0, -1), 3],
        "SubfindID": [7] * 9 + [11],
        "SubhaloID": list(range(10)),
        "DescendantID": [-1, *range(8), 5],
        "FirstProgenitorID": [*range(1, 9), -1, -1],
        "NextProgenitorID": [-1] * 6 + [9] + [-1] * 3,
    }
    # Only the exported study survives. Opt out of file journal comparisons.
    with Database("sqlite://", journal_mode=None) as db:
        cats = {}
        for snap, n in enumerate([1, 2, 3, 1, 2, 2, 4, 3, 3], 1):
            particles = write_snapshot(directory / f"snap_{snap}")
            particles["grp"] = np.zeros(4, dtype=int)
            source = db.register(particles, simulation="box", snapshot=str(snap))
            cat = db.register_catalogue(source, HaloNumberCatalogue(particles, array="grp"), name="groups")
            cat.halos[0].subhalos.register(7, particles=particles[:n])
            cat.halos[0].subhalos.register(8, particles=particles[4 - n :])
            cats[snap] = cat
        table_path = directory / "first.json"
        tree = db.import_sublink(links, name="galaxy", revision="1", root=(9, 7), catalogues=cats)
        calculations = {"M": ParamSum("mass"), "sSFR": Activity(), "n": MemberCount()}
        tree.study(calculations={**calculations, "absent": ParamSum("missing_field")}).run(errors="collect").save(
            table_path
        )
        other_links = {**links, "SubfindID": [8] * 9 + [11]}
        second = db.import_sublink(other_links, name="second", revision="1", root=(9, 8), catalogues=cats)
        other = second.study(calculations=calculations).run()
    return StudyTable.load(table_path), tree, other


def test_merger_window_picks_physical_time_without_interpolation(branches):
    table, tree, _ = branches
    events = merger_changes(table, tree, "M")
    (window,) = event_windows(
        table,
        events,
        ["M", "sSFR"],
        times_gyr=TIMES,
        offsets_gyr=[-0.5, -0.2, 0, 0.17, 0.6],
        tolerance_gyr=0.1,
        units={"M": "kg"},
    )
    assert window.anchor == (4, 7)
    assert window.event == events[0]
    # The two neighbors at 0.2 and 0.4 are tied around the target of 0.3.
    assert window.keys == (None, (2, 7), (4, 7), (5, 7), (7, 7))
    np.testing.assert_allclose(window.actual_offsets_gyr, [np.nan, -0.3, 0, 0.15, 0.6])
    assert window.reasons["M"] == ("outside_branch", None, None, None, None)
    assert window.refs["M"][3] == table.timeline.cell((5, 7), "M").ref
    assert window.refs["M"][3] is not None
    assert str(window.values["M"].units) == "kg"
    np.testing.assert_allclose(window.values["M"].in_units("Msol"), [np.nan, 3, 1, 3, 10])
    np.testing.assert_allclose(window.values["sSFR"].in_units("Gyr^-1"), [np.nan, 0.5, 2, 0.5, 0])


@pytest.mark.parametrize("prefer, expected", [("earlier", 2), ("later", 3), ("nearest", 3)])
def test_one_sided_time_sampling_and_spin_flip_anchor(branches, prefer, expected):
    changes = (
        SpinChange((1, 7), (2, 7), 0, False, None),
        SpinChange((2, 7), (3, 7), None, None, "undefined_spin"),
        SpinChange((3, 7), (4, 7), 120, True, None),
    )
    (window,) = event_windows(branches[0], changes, ["M"], times_gyr=TIMES, offsets_gyr=[-0.11], prefer=prefer)
    assert window.keys == ((expected, 7),)
    assert window.event == changes[-1]
    assert window.anchor == (4, 7)


def test_missing_and_out_of_tolerance_targets_are_not_replaced_by_valid_neighbors(branches):
    table, tree, _ = branches
    events = merger_changes(table, tree, "M")
    part = table.where(lambda row: row.object != table.objects[-3])
    (window,) = event_windows(part, events, ["M"], times_gyr=TIMES, offsets_gyr=[-0.1, 0.1, 2], tolerance_gyr=0.04)
    assert window.reasons["M"] == ("filtered_out", "outside_tolerance", "outside_branch")
    assert window.refs["M"] == (None, None, None)
    assert np.isnan(window.values["M"]).all()
    summary = stack_events([window])
    assert np.isnan(summary.values["M"]).all()
    np.testing.assert_array_equal(summary.counts["M"], [0, 0, 0])


def test_distinct_offsets_cannot_reuse_a_sparse_output(branches):
    table, tree, _ = branches
    (window,) = event_windows(
        table, merger_changes(table, tree, "M"), ["M"], times_gyr=TIMES, offsets_gyr=[0.12, 0.15, 0.16]
    )
    assert window.reasons["M"] == ("repeated_snapshot", None, "repeated_snapshot")
    np.testing.assert_allclose(window.values["M"], [np.nan, 3, np.nan])
    assert window.refs["M"][0] is None


def test_overlapping_events_share_one_contribution_per_output_and_offset(branches):
    first = branches[0]
    events = threshold_crossings(first, "sSFR", 1)
    # Crossing times 0.2 and 0.4 shifted by 1.02 are both closest to 1.3.
    windows = event_windows(first, events[:2], ["M"], times_gyr=TIMES, offsets_gyr=[1.02])
    assert windows[0].keys == windows[1].keys == ((8, 7),)
    np.testing.assert_array_equal(stack_events(windows).counts["M"], [1])


def test_other_inputs_cannot_supply_event_measurements(branches):
    table, tree, second = branches
    (event,) = merger_changes(table, tree, "M")
    foreign = second.timeline.cell((4, 8), "M").ref
    bad = replace(event, after_ref=foreign)
    invalid_interval = SpinChange((3, 8), (4, 7), 180.0, True, None)
    for candidate in (bad, invalid_interval):
        with pytest.raises(ValueError, match="branch"):
            event_windows(table, [candidate], ["M"], times_gyr=TIMES, offsets_gyr=[0])


def test_columns_preserve_independent_missing_reasons_and_unitless_values(branches):
    table, tree, _ = branches
    (window,) = event_windows(
        table, merger_changes(table, tree, "M"), ["M", "absent", "n"], times_gyr=TIMES, offsets_gyr=[0]
    )
    assert window.reasons["absent"] == ("failed",)
    assert window.refs["M"][0] is not None
    per_field = stack_events([window])
    assert per_field.counts["M"][0] == 1 and per_field.counts["absent"][0] == 0
    assert np.isnan(per_field.values["absent"]).all()
    assert not hasattr(per_field.values["n"], "units")
    assert per_field.values["n"][1, 0] == 1


def test_event_percentile_and_within_galaxy_median_preserve_finite_extremes(branches):
    table, _, _ = branches
    events = threshold_crossings(table, "sSFR", 1, direction="falling")[:2]
    windows = event_windows(table, events, ["M"], times_gyr=TIMES, offsets_gyr=[0])
    pair = [replace(w, values={"M": np.array([v])}) for w, v in zip(windows, [-1e308, 1e308], strict=True)]
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(stack_events(pair, percentiles=[25, 75]).values["M"][:, 0], [-5e307, 5e307])
        same = [replace(w, values={"M": np.array([1e308])}) for w in windows]
        assert stack_events(same, weight_by="galaxy", percentiles=[50]).values["M"][0, 0] == 1e308


def test_stack_converts_units_counts_unique_measurements_and_weights_galaxies(branches):
    first, _, second = branches
    # First galaxy has M=3,10, the second galaxy has M=9 at sSFR transitions.
    a = threshold_crossings(first, "sSFR", 1, direction="falling")
    b = threshold_crossings(second, "sSFR", 1, direction="rising")
    # Falling crossings are snapshots 2 and 5 (both M=3). Use a separate transition for M=10.
    a = (a[0], threshold_crossings(first, "M", 9)[0])
    w1 = event_windows(first, a, ["M", "sSFR"], times_gyr=TIMES, offsets_gyr=[0])
    w2 = event_windows(second, b[:1], ["M", "sSFR"], times_gyr=TIMES, offsets_gyr=[0], units={"M": "kg"})
    stack = stack_events(w1 + w2 + w1, percentiles=[0, 50, 100])
    np.testing.assert_allclose(stack.values["M"].in_units("Msol")[:, 0], [3, 9, 10])
    np.testing.assert_array_equal(stack.counts["M"], [3])
    np.testing.assert_array_equal(stack.galaxy_counts["M"], [2])
    equal = stack_events(w1 + w2, percentiles=[50], weight_by="galaxy")
    np.testing.assert_allclose(equal.values["M"], [[(6.5 + 9) / 2]])
    assert equal.percentiles == (50.0,) and equal.offsets_gyr == (0.0,)


def test_quenching_requires_persistence_and_rejuvenation_recovers_at_equality(branches):
    table = branches[0]
    low, high = quenching_events(table, "sSFR", "1 Gyr^-1", times_gyr=TIMES, min_duration_gyr=0.2)
    assert (low.kind, low.earlier, low.anchor) == ("quenching", (4, 7), (5, 7))
    assert (high.kind, high.earlier, high.anchor) == ("rejuvenation", (7, 7), (8, 7))
    assert low.after_ref == table.timeline.cell((5, 7), "sSFR").ref
    assert low.after_ref is not None
    assert float(high.after.in_units("Gyr^-1")) == pytest.approx(1)
    assert len(quenching_events(table, "sSFR", 1e-9, times_gyr=TIMES, min_duration_gyr=0)) == 4
    assert not quenching_events(table, "sSFR", 1e-9, times_gyr=TIMES, min_duration_gyr=0.6)
    windows = event_windows(table, [low, high], ["M"], times_gyr=TIMES, offsets_gyr=[0])
    assert [w.anchor for w in windows] == [(5, 7), (8, 7)]


def test_quenching_does_not_bridge_incomplete_intervals(branches):
    table = branches[0]
    part = table.where(lambda row: row.object != table.objects[-6])
    for selection, limit in ((part, None), (table, 0.19)):
        events = quenching_events(
            selection, "sSFR", "1 Gyr^-1", times_gyr=TIMES, min_duration_gyr=0.2, max_gap_gyr=limit
        )
        assert not any(e.kind == "quenching" for e in events)


@pytest.mark.parametrize(
    "options",
    [
        {"times_gyr": {}},
        {"times_gyr": {**TIMES, 5: np.nan}},
        {"times_gyr": {**TIMES, 5: 0.4}},
        {"offsets_gyr": []},
        {"offsets_gyr": [1, 1]},
        {"offsets_gyr": [True]},
        {"offsets_gyr": [np.inf]},
        {"fields": []},
        {"fields": ["M", "M"]},
        {"fields": "M"},
        {"prefer": "first"},
        {"tolerance_gyr": -1},
    ],
)
def test_invalid_time_matching_inputs(branches, options):
    table, tree, _ = branches
    settings = {"times_gyr": TIMES, "offsets_gyr": [0], "fields": ["M"], **options}
    with pytest.raises(ValueError):
        event_windows(table, merger_changes(table, tree, "M"), **settings)


def test_mismatched_history_and_stack_axes_fail(branches):
    table, tree, second = branches
    events = merger_changes(table, tree, "M")
    with pytest.raises(ValueError, match="anchor|branch"):
        event_windows(second, events, ["M"], times_gyr=TIMES, offsets_gyr=[0])
    kwargs = {"times_gyr": TIMES, "offsets_gyr": [0]}
    windows = event_windows(table, events, ["M"], **kwargs)
    with pytest.raises(ValueError, match="offset"):
        stack_events(windows + event_windows(table, events, ["M"], times_gyr=TIMES, offsets_gyr=[0.1]))
    with pytest.raises(ValueError, match="field"):
        stack_events(windows + event_windows(table, events, ["sSFR"], **kwargs))
    for invalid in ([], [np.nan], [-1], [101], [True]):
        with pytest.raises(ValueError):
            stack_events(windows, percentiles=invalid)
    with pytest.raises(ValueError):
        stack_events([], percentiles=[50])


@pytest.mark.parametrize("name", ["threshold", "min_duration_gyr", "max_gap_gyr"])
def test_invalid_activity_criteria(branches, name):
    options = {"threshold": "1 Gyr^-1", "min_duration_gyr": 0, name: -1}
    with pytest.raises(ValueError):
        quenching_events(branches[0], "sSFR", times_gyr=TIMES, **options)
    with pytest.raises(ValueError, match="units"):
        quenching_events(branches[0], "M", "1 Gyr^-1", times_gyr=TIMES, min_duration_gyr=0)
