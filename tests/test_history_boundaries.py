"""Detached branch observations at conversion and receipt boundaries."""

from dataclasses import replace

import numpy as np
import pytest
from pynbody.array import SimArray as A

import pynbodyext.properties as p
from pynbodyext import StudyTable
from pynbodyext.calculate import RecordRef
from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.calculate.study.definition import ObjectRef, StudyDefinition, Timeline
from pynbodyext.calculate.study.table import SavedResultRef, StudyCell


def branch(values, version="v1", field="mass", project="box"):
    uid = "00000000-0000-0000-0000-000000000001"
    points = tuple((i, 7, None) for i in range(len(values), 0, -1))
    axis = Timeline(project, "main", "rev", points)
    objects = tuple(
        ObjectRef(uid, ("sim", project, i), ("catalogue", str(i), "subhalo", sim_identity_key((j,))), str(i))
        for i, j, _ in points
    )
    sig = p.ParamSum(field).to_signature()
    definition = StudyDefinition(uid, objects, (("x", sig.to_json(full=True)),), axis)
    cells = {}
    for obj, value in zip(objects, reversed(values), strict=True):
        ref = SavedResultRef(uid, RecordRef(obj.signature, sig.hash, version_id=version))
        cells[obj.key, "x"] = (
            StudyCell("succeeded", value, ref, from_store=True)
            if value is not None
            else StudyCell("missing", reason="not_found")
        )
    return StudyTable(definition, "collect", 1.0, 2.0, None, None, "keep", tuple(o.key for o in objects), cells)


def activity(history, unit, threshold):
    table = branch([None if v is None else A(v, unit) for v in history], field="sSFR")
    clock = {i: i / 10 for i in range(1, len(history) + 1)}
    events = p.quenching_events(table, "x", threshold, times_gyr=clock, min_duration_gyr=0.1)
    return [(e.kind, e.anchor[0]) for e in events]


@pytest.mark.parametrize("unit,value", [("yr^-1", 1e-10), ("Myr^-1", 1e-4), ("Gyr^-1", 0.1)])
def test_sustained_rejuvenation_at_converted_threshold(unit, value):
    for cut in (A(0.1, "Gyr^-1"), "0.1 Gyr^-1", 1e-10):
        assert activity([0.0, value, value], unit, cut) == [("rejuvenation", 2)]
        assert activity([0.0, value * 0.9999, value * 0.9999], unit, cut) == []
        assert activity([0.0, value, value * 1.0001], unit, cut) == [("rejuvenation", 2)]
        assert activity([0.0, value, None, value], unit, cut) == []


def window(m, version="v1"):
    table = branch([A(1.0, "Msol"), A(m, "Msol")], version=version)
    (event,) = p.threshold_crossings(table, "x", "2 Msol")
    (win,) = p.event_windows(table, [event], ["x"], times_gyr={1: 0.0, 2: 1.0}, offsets_gyr=[0.0])
    return win


@pytest.mark.parametrize("weight_by", ["event", "galaxy"])
def test_identical_receipts_and_version_selection_are_order_independent(weight_by):
    a, b = window(3.0), window(9.0, "v2")
    ref = a.refs["x"][0]
    address = (ref.database_id, ref.cache_key)
    repeated = p.stack_events([a, a], weight_by=weight_by)
    assert repeated.counts["x"][0] == repeated.galaxy_counts["x"][0] == 1
    for pair in ((a, b), (b, a), (a, window(3.0, "v2"))):
        with pytest.raises(ValueError, match="version"):
            p.stack_events(pair, weight_by=weight_by)
        result = p.stack_events(pair, weight_by=weight_by, versions={address: "v1"})
        assert result.counts["x"][0] == 1 and result.values["x"][1, 0] == 3.0
        with pytest.raises(ValueError, match="version"):
            p.stack_events(pair, weight_by=weight_by, versions={address: "absent"})


def test_no_receipt_or_inconsistent_observation():
    a = window(3.0)
    bare = replace(a, refs={"x": (None,)})
    equivalent = replace(bare, values={"x": bare.values["x"].in_units("kg")})
    assert p.stack_events([bare, equivalent]).counts["x"][0] == 1
    invalid = replace(bare, values={"x": A([np.nan], "Msol")}, reasons={"x": ("missing",)})
    skipped = replace(invalid, reasons={"x": ("outside_tolerance",)})
    assert p.stack_events([skipped, bare]).counts["x"][0] == 1
    for other in (a, invalid, replace(bare, values={"x": A([4.0], "Msol")})):
        for pair in ((bare, other), (other, bare)):
            with pytest.raises(ValueError, match="Conflicting"):
                p.stack_events(pair)
    with pytest.raises(ValueError, match="Conflicting"):
        p.stack_events([a, window(9.0)])


def test_duplicate_input_or_calculator_mismatch():
    a = window(3.0)
    ref = a.refs["x"][0]
    for replacement in (
        {"calculator_signature_hash": p.ParamSum("vel").to_signature().hash},
        {"sim_signature": ("sim", "other")},
    ):
        changed = replace(ref, record_ref=replace(ref.record_ref, **replacement))
        with pytest.raises(ValueError, match="Conflicting"):
            p.stack_events([a, replace(a, refs={"x": (changed,)})])


def test_crossing_uses_conversion_precision_only_when_needed():
    below = np.nextafter(1e-10, 0.0)
    table = branch([A(0.0, "yr^-1"), A(below, "yr^-1"), A(1e-10, "yr^-1")], field="sSFR")
    (event,) = p.threshold_crossings(table, "x", 1e-10)
    assert event.anchor == (3, 7)
    assert activity([0, below, below], "yr^-1", 1e-10) == []
    table = branch([A(0.0, "yr^-1"), A(1e-10, "yr^-1")], field="sSFR")
    (event,) = p.threshold_crossings(table, "x", A(0.1, "Gyr^-1"))
    assert event.anchor == (2, 7)


def test_manual_mask_or_failure_cannot_select_a_hidden_value():
    a = window(3.0)
    missing = replace(a, values={"x": np.ma.array(a.values["x"], mask=True)})
    assert p.stack_events([missing]).counts["x"][0] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        p.stack_events([a, missing])
    with pytest.raises(ValueError, match="Conflicting"):
        p.stack_events([a, replace(a, reasons={"x": ("not_found",)})])
