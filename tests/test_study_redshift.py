"""Cross-simulation comparisons on independent, detached branch tables."""

import numpy as np
import pytest
from test_branch_study import branch
from test_database_trees import catalogue

import pynbodyext as pe
from pynbodyext.properties import ParamSum

LEFT_Z = {99: 0.0, 97: 0.125, 96: 0.25, 95: 0.5, 93: 2.0}
RIGHT_Z = {80: 0.0, 77: 0.5, 72: 1.5}


@pytest.fixture(scope="module")
def histories(tmp_path_factory):
    path = tmp_path_factory.mktemp("histories")
    with pe.Database(path / "a.sqlite") as a, pe.Database(path / "b.sqlite") as b:
        left = branch(a, path).study(calculations={"M": ParamSum("mass")}).run()
        other = {
            "SubhaloID": [12, 77, 41],
            "SnapNum": [80, 77, 72],
            "SubfindID": [8, 1, 8],
            "FirstProgenitorID": [77, 41, -1],
            "DescendantID": [-1, 12, 77],
        }
        cats = {s: catalogue(b, path / f"b_{s}", s, simulation="other")[0] for s in (80, 72)}
        tree = b.import_sublink(other, name="coarse", revision="1", root=(80, 8), catalogues=cats)
        right = tree.study(calculations={"mass": ParamSum("mass")}).run()
        right.save(path / "table.json")
        plain = a.study(objects=left.objects, calculations=left.calculations).collect()
    return left, pe.StudyTable.load(path / "table.json"), plain


def test_align_redshift_keeps_the_reference_axis_and_reuses_nearest_recorded_snapshots(histories):
    left, right, _ = histories
    aligned = left.align_redshift(right, redshifts=LEFT_Z, other_redshifts=RIGHT_Z, max_delta_z=0.25)
    # At z=0.25 both candidates are equidistant. The first recorded point wins.
    assert [m.left for m in aligned.matches] == [(99, 7), (97, 8), (96, 4), (95, 3), (93, 8)]
    assert [m.right for m in aligned.matches] == [(80, 8), (80, 8), (80, 8), (77, 1), (72, 8)]
    assert [m.matched for m in aligned.matches] == [True, True, True, True, False]
    assert [m.left_z for m in aligned.matches] == list(LEFT_Z.values())
    assert [m.right_z for m in aligned.matches] == [0, 0, 0, 0.5, 1.5]
    assert [m.delta_z for m in aligned.matches] == [0, -0.125, -0.25, 0, -0.5]
    a, b = aligned.columns("M", "mass", units="kg")
    assert str(a.units) == str(b.units) == "kg"
    assert a.mask.tolist() == [False, True, True, True, False]
    assert b.mask.tolist() == [False, False, False, True, True]
    np.testing.assert_allclose(b.compressed(), right.timeline.column("mass", units="kg")[0])
    pairs = aligned.cells("M", "mass")
    assert pairs[0][0].ref.database_id != pairs[0][1].ref.database_id
    assert pairs[1][1].ref == pairs[0][1].ref == right.timeline.cell((80, 8), "mass").ref
    assert [x.reason for x, _ in pairs] == [
        None,
        "unbound_catalogue",
        "unregistered_subhalo",
        "unknown_membership",
        None,
    ]
    assert pairs[3][1].reason == "unbound_catalogue"
    assert pairs[4][1].reason == "outside_tolerance" and pairs[4][1].ref is None
    assert right.timeline.cell((72, 8), "mass").has_value


def test_alignment_keeps_filtered_nodes_and_handles_zero_tolerance(histories):
    left, _, _ = histories
    limited = left.where(lambda row: row.object == left.objects[1])
    result = left.align_redshift(limited, redshifts=LEFT_Z, other_redshifts=LEFT_Z, max_delta_z=0)
    assert all(m.matched for m in result.matches)
    assert result.cells("M")[0][1].reason == "filtered_out"
    assert result.columns("M")[1].mask.tolist() == [True, True, True, True, False]
    with pytest.raises(KeyError):
        result.cells("missing")


def test_alignment_uses_supplied_coordinates_including_unsorted_duplicate_redshifts(histories):
    left, right, _ = histories
    other_z = {72: 0.0, 77: 0.0, 80: np.float64(0.5), 71: 2.0}
    aligned = left.align_redshift(right, redshifts=LEFT_Z, other_redshifts=other_z)
    other_z.clear()
    assert [m.right[0] for m in aligned.matches] == [77, 77, 80, 80, 80]
    assert all(m.matched for m in aligned.matches)
    assert aligned.matches[1].delta_z == -0.125


def test_decimal_boundary_ties_and_tolerance_are_consistent(histories):
    left, right, _ = histories
    zs = {**LEFT_Z, 99: 0.3, 97: 0.8}
    others = {80: 0.4, 77: 0.2, 72: 0.7}
    aligned = left.align_redshift(right, redshifts=zs, other_redshifts=others, max_delta_z=0.1)
    assert aligned.matches[0].right == (80, 8)
    assert aligned.matches[0].matched and aligned.matches[1].matched
    assert aligned.matches[1].delta_z == pytest.approx(-0.1)
    exact = left.align_redshift(right, redshifts=zs, other_redshifts=others, max_delta_z=0)
    assert exact.columns("M", "mass")[1].mask.all()
    assert not any(m.matched for m in exact.matches)


@pytest.mark.parametrize("bad", [np.inf, np.nan, True, -1.0, "1", None, pytest.param(10**400, id="overflow")])
def test_alignment_requires_physical_redshifts_for_each_recorded_point(histories, bad):
    left, right, _ = histories
    with pytest.raises(ValueError, match="redshift.*77"):
        left.align_redshift(right, redshifts=LEFT_Z, other_redshifts={**RIGHT_Z, 77: bad})


@pytest.mark.parametrize("bad", [-0.1, np.nan, np.inf, False, "0.1"])
def test_alignment_rejects_invalid_tolerance(histories, bad):
    left, right, _ = histories
    with pytest.raises(ValueError, match="max_delta_z"):
        left.align_redshift(right, redshifts=LEFT_Z, other_redshifts=RIGHT_Z, max_delta_z=bad)


def test_alignment_requires_two_timelines_and_complete_maps(histories):
    left, right, plain = histories
    for x, y in [(plain, right), (left, plain)]:
        with pytest.raises(ValueError, match="timeline"):
            x.align_redshift(y, redshifts=LEFT_Z, other_redshifts=RIGHT_Z)
    with pytest.raises(ValueError, match="redshift.*99"):
        left.align_redshift(right, redshifts={}, other_redshifts=RIGHT_Z)
