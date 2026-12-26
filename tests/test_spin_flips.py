"""Disk reorientation on recorded branch intervals, including missing data."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.halo.number_array import HaloNumberCatalogue

from pynbodyext import Database, StudyTable
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AngMomVec, CenVel, ParamSum, SpinProfile, spin_flips


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    directory = tmp_path_factory.mktemp("spin-history")
    (directory / "units.param").write_text("dKpcUnit = 1\ndMsolUnit = 1\nbComove = 0\n", encoding="utf-8")
    # In chronological order the angular momenta point along +z, -z, +y, gap, -y.
    motion = {2: [0, 1, 0], 4: [0, -2, 0], 5: [0, 0, -1], 9: [0, 0, 1]}
    # Only the exported study survives. Opt out of file journal comparisons.
    with Database("sqlite://", journal_mode=None) as db:
        catalogues = {}
        for snap, vel in motion.items():
            path = directory / f"snapshot_{snap:03d}"
            sim = pynbody.new(star=2)
            sim["pos"] = SimArray([[1.0, 0, 0], [-1.0, 0, 0]], "kpc")
            sim["vel"] = SimArray([vel, np.negative(vel)], "km s^-1", dtype=float)
            sim["mass"] = SimArray([1.0, 1.0], "Msol")
            sim.properties["time"] = 0.0
            sim.write(fmt=pynbody.snapshot.tipsy.TipsySnap, filename=str(path))
            particles = pynbody.load(str(path))
            particles.physical_units()
            particles["grp"] = np.zeros(len(particles), dtype=int)
            source = db.register(particles, simulation="box", snapshot=str(snap))
            cat = db.register_catalogue(source, HaloNumberCatalogue(particles, array="grp"), name="groups")
            cat.halos[0].subhalos.register(7, particles=particles[:])
            catalogues[snap] = cat
        links = {
            "SnapNum": [9, 6, 5, 4, 2],
            "SubfindID": [7] * 5,
            "SubhaloID": [40, 41, 42, 43, 44],
            "DescendantID": [-1, 40, 41, 42, 43],
            "FirstProgenitorID": [41, 42, 43, 44, -1],
        }
        tree = db.import_sublink(links, name="disk", revision="1", root=(9, 7), catalogues=catalogues)
        table = tree.study(
            calculations={
                "J": AngMomVec(),
                "disk": SpinProfile([0, 0, 1]),
                "mass": ParamSum("mass"),
                "velocity": CenVel(),
                "empty": SpinProfile([0, 0, 1], component=FamilyFilter("gas")),
                "failed": ParamSum("absent_field"),
            }
        ).run(errors="collect")
        table.save(directory / "history.json")
        plain = db.study(objects=table.objects, calculations={"J": AngMomVec()}).collect()
    return StudyTable.load(directory / "history.json"), plain


def test_spin_flips_measure_each_recorded_interval_in_time_order(history):
    table, _ = history
    receipt = table.timeline.cell((4, 7), "J").ref
    steps = spin_flips(table, "J")
    assert [(item.earlier, item.later) for item in steps] == [
        ((2, 7), (4, 7)),
        ((4, 7), (5, 7)),
        ((5, 7), (6, 7)),
        ((6, 7), (9, 7)),
    ]
    assert [item.angle_deg for item in steps] == [180.0, 90.0, None, None]
    assert [item.flipped for item in steps] == [True, False, None, None]
    assert [item.reason for item in steps] == [None, None, "unbound_catalogue", "unbound_catalogue"]
    assert table.timeline.cell((4, 7), "J").ref == receipt
    assert receipt is not None
    assert spin_flips(table, "disk") == steps


def test_maximum_snapshot_gap_and_threshold_are_explicit(history):
    steps = spin_flips(history[0], "J", threshold_deg=60, max_snapshot_gap=1)
    assert steps[0].reason == "snapshot_gap" and steps[0].flipped is None
    assert steps[1].flipped is True


def test_excluding_a_row_does_not_join_unrelated_neighbours(history):
    table, _ = history
    trimmed = table.where(lambda row: row.object != table.objects[-2])
    steps = spin_flips(trimmed, "J")
    assert [item.reason for item in steps[:2]] == ["filtered_out", "filtered_out"]
    assert all(item.flipped is None for item in steps)


def test_undefined_and_failed_measurements_are_distinct_from_alignment(history):
    table, _ = history
    for label, reason in (("empty", "undefined_spin"), ("failed", "failed")):
        first = spin_flips(table, label)[0]
        assert first.flipped is None and first.angle_deg is None
        assert first.reason == reason


def test_invalid_columns_and_non_branch_tables_fail_explicitly(history):
    table, plain = history
    with pytest.raises(ValueError, match="timeline"):
        spin_flips(plain, "J")
    with pytest.raises(KeyError):
        spin_flips(table, "unknown")
    with pytest.raises(ValueError, match="vector"):
        spin_flips(table, "mass")
    with pytest.raises(ValueError, match="units"):
        spin_flips(table, "velocity")


@pytest.mark.parametrize("threshold", [True, np.inf, -1, np.nan, 181, "90"])
def test_invalid_flip_angle(history, threshold):
    with pytest.raises(ValueError, match="threshold_deg"):
        spin_flips(history[0], "J", threshold_deg=threshold)


@pytest.mark.parametrize("limit", [True, -1, 0, 1.5])
def test_invalid_snapshot_separation(history, limit):
    with pytest.raises(ValueError, match="max_snapshot_gap"):
        spin_flips(history[0], "J", max_snapshot_gap=limit)
