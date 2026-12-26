"""Changes at a threshold or merger on a recorded, possibly sparse branch."""

import numpy as np
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.properties import CenPos, ParamSum, merger_changes, threshold_crossings
from pynbodyext.sublink import SubLinkTree


@pytest.fixture(scope="module")
def links():
    # Main branch masses from past to present are 1, 3, 6, 3, 1 and 3 Msol.
    # The last merger has two companions, one on a different snapshot.
    return {
        "SnapNum": [12, 10, 8, 7, 6, 4, 10, 9, 6],
        "SubfindID": [7] * 6 + [9, 10, 9],
        "SubhaloID": [23, 1, 22, 5, 2, 20, 10, 11, 12],
        "DescendantID": [-1, 23, 1, 22, 5, 2, 23, 23, 5],
        "FirstProgenitorID": [1, 22, 5, 2, 20, -1, -1, -1, -1],
        "NextProgenitorID": [-1, 10, -1, -1, 12, -1, 11, -1, -1],
    }


@pytest.fixture(scope="module")
def histories(tmp_path_factory, links):
    directory = tmp_path_factory.mktemp("events")
    # Only the exported study survives. Opt out of file journal comparisons.
    with Database("sqlite://", journal_mode=None) as db:
        cats = {}
        for snap, count in [(4, 1), (6, 2), (7, 3), (8, 2), (10, 1), (12, 2)]:
            particles = write_snapshot(directory / f"snap_{snap}")
            particles["grp"] = np.zeros(4, dtype=int)
            source = db.register(particles, simulation="box", snapshot=str(snap))
            cat = db.register_catalogue(source, HaloNumberCatalogue(particles, array="grp"), name="groups")
            cat.halos[0].subhalos.register(7, particles=particles[:count])
            cats[snap] = cat
        tree = db.import_sublink(links, name="galaxy", revision="1", root=(12, 7), catalogues=cats)
        table = tree.study(calculations={"M": ParamSum("mass"), "center": CenPos("com")}).run()
        table.save(directory / "table.json")
        plain = db.study(objects=table.objects, calculations=table.calculations).collect()
        other = db.import_sublink(links, name="galaxy", revision="2", root=(12, 7))
    return StudyTable.load(directory / "table.json"), tree, plain, other


def test_changes_use_main_progenitor_order_and_only_compare_contemporaneous_masses(histories):
    table, tree, _, _ = histories
    masses = {(6, 7): 3, (6, 9): 1, (10, 7): 1, (10, 9): SimArray(4.0, "Msol").in_units("kg"), (9, 10): 1}
    early, late = merger_changes(table, tree, "M", masses=masses)
    assert early.kind == "merger" and early.anchor == (7, 7)
    assert early.progenitors == ((6, 7), (6, 9))
    assert early.mass_ratios == pytest.approx((1 / 3,))
    assert (early.earlier, early.later) == ((6, 7), (7, 7))
    assert float(early.before.in_units("Msol")) == 3
    assert float(early.after.in_units("Msol")) == 6
    assert float(early.delta.in_units("Msol")) == 3 and early.fractional_change == 1
    assert late.anchor == (12, 7)
    assert late.progenitors == ((10, 7), (10, 9), (9, 10))
    assert late.mass_ratios[0] == pytest.approx(0.25) and late.mass_ratios[1] is None
    assert late.before_ref == table.timeline.cell(late.earlier, "M").ref
    assert late.after_ref == table.timeline.cell(late.later, "M").ref
    assert late.after_ref is not None


def test_event_windows_count_links_and_preserve_unavailable_endpoints(histories):
    table, tree, _, _ = histories
    early, late = merger_changes(table, tree, "M", before=2, after=1, units="kg")
    assert early.mass_ratios == (None,)
    assert early.earlier == (4, 7) and early.later == (8, 7)
    assert str(early.delta.units) == "kg"
    assert float(early.delta.in_units("Msol")) == pytest.approx(2)
    assert late.reason == "outside_branch" and late.later is None and late.earlier == (8, 7)
    assert late.delta is late.fractional_change is None
    early, late = merger_changes(table, tree, "M", max_snapshot_gap=1)
    assert early.reason is None and late.reason == "snapshot_gap" and late.delta is None


def test_threshold_ties_and_crossings_are_chronological(histories):
    table = histories[0]
    events = threshold_crossings(table, "M", 3)
    assert [(event.kind, event.earlier[0], event.later[0]) for event in events] == [
        ("rising", 4, 6),
        ("falling", 8, 10),
        ("rising", 10, 12),
    ]
    assert events[1].fractional_change == pytest.approx(-2 / 3)
    assert float(events[1].delta.in_units("Msol")) == -2
    assert not threshold_crossings(table, "M", 3, max_snapshot_gap=1)
    falling = threshold_crossings(table, "M", "3 Msol", direction="falling", units="kg")
    assert len(falling) == 1 and falling[0].anchor == (10, 7)


def test_filtered_node_is_not_skipped_inside_an_event_window(histories):
    table, tree, _, _ = histories
    # Remove snap 6. A comparison from snap 4 to snap 7 must remain unknown.
    part = table.where(lambda row: row.object != table.objects[-2])
    early = merger_changes(part, tree, "M", before=2)[0]
    assert early.reason == "filtered_out" and early.delta is None
    assert early.before_ref is not None and early.after_ref is not None
    assert [e.anchor[0] for e in threshold_crossings(part, "M", 3)] == [10, 12]


def test_mismatched_trees_and_non_scalar_values_fail(histories):
    table, tree, plain, other = histories
    with pytest.raises(ValueError, match="timeline"):
        merger_changes(plain, tree, "M")
    with pytest.raises(ValueError, match="revision"):
        merger_changes(table, other, "M")
    with pytest.raises(ValueError, match="branch"):
        merger_changes(table, SubLinkTree(node for node in tree if node.snap_num < 12), "M")
    with pytest.raises(ValueError, match="scalar"):
        threshold_crossings(table, "center", 1)
    with pytest.raises(ValueError, match="units"):
        threshold_crossings(table, "M", "3 kpc")
    with pytest.raises(ValueError, match="mass"):
        merger_changes(table, tree, "M", masses={(6, 7): 3, (6, 9): -1})


@pytest.mark.parametrize("value", [np.nan, np.inf, True, 1j])
def test_bad_thresholds_are_rejected(histories, value):
    with pytest.raises(ValueError, match="threshold"):
        threshold_crossings(histories[0], "M", value)


@pytest.mark.parametrize("kwargs", [{"before": 0}, {"after": -1}, {"after": True}, {"max_snapshot_gap": 1.5}])
def test_bad_offsets_are_rejected(histories, kwargs):
    with pytest.raises(ValueError):
        merger_changes(histories[0], histories[1], "M", **kwargs)


def test_other_database_cannot_supply_matching_coordinates_and_tree_version(histories, tmp_path, links):
    table = histories[0]
    with Database(tmp_path / "second.sqlite") as db:
        db.import_sublink(links, name="galaxy", revision="1", root=(12, 7))
        unrelated = db.tree("galaxy", revision="1")
    with pytest.raises(ValueError, match="database"):
        merger_changes(table, unrelated, "M")
