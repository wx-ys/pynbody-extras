"""Object-level reductions of saved profiles and time-dependent arrays."""

import numpy as np
import pytest
from pynbody.array import SimArray
from test_database import write_snapshot

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import align_results, stack_results


def test_frames_keep_missing_measurements_and_resolve_ties_before_stacking():
    samples = [SimArray([6.0, np.nan], "kpc"), SimArray([0.0, 1000], "pc"), None, SimArray([2.0, 1.0], "kpc")]
    result = align_results(
        samples,
        objects=["a", "a", "b", "b"],
        coordinates=SimArray([3.0, 1.0, 1.0, 3.0], "Gyr"),
        targets=SimArray([1000, 2000, 3000, 4000], "Myr"),
        tolerance="1 Gyr",
    )
    assert result.objects == ("a", "b")
    np.testing.assert_allclose(result.coordinates.in_units("Gyr"), [1, 2, 3, 4])
    np.testing.assert_array_equal(result.indices, [[1, -1, 0, -1], [2, -1, 3, -1]])
    assert result.reasons[1] == ("missing", "repeated_snapshot", None, "outside_branch")
    np.testing.assert_allclose(result.values[0, 0], [0, 1])
    summary = stack_results(result, percentiles=[50])
    np.testing.assert_array_equal(summary.counts[0], [[1, 1], [0, 0], [2, 1], [0, 0]])
    np.testing.assert_allclose(summary.coverage[0, 2], [1, 0.5])
    np.testing.assert_allclose(summary.mean.in_units("pc")[0, 2], [4000, 1000])
    np.testing.assert_allclose(summary.percentiles[0, 0, 2], [4, 1])


def test_profile_coarsening_normalization_and_grouping():
    data = [
        {"radial_edges": [0, 1, 2, 4], "T": SimArray([2.0, 4.0, 1.0], "K"), "mass": [1, 3, 1]},
        {"radial_edges": [0, 4, 8], "T": SimArray([5.0, 8.0], "2 K"), "mass": [1, 0]},
        None,
    ]
    aligned = align_results(
        data, field="T", radial=True, scales_kpc=[4, 8, np.nan], coarsen_to=[0, 0.5, 1], weight_field="mass"
    )
    np.testing.assert_allclose(aligned.radial_edges, [0, 0.5, 1])
    out = stack_results(aligned, groups=["low", "high", "high"])
    assert out.groups == ("low", "high")
    np.testing.assert_array_equal(out.population, [1, 2])
    np.testing.assert_allclose(out.mean[:, 0], [[3.5, 1], [10, np.nan]])
    np.testing.assert_allclose(out.coverage[:, 0], [[1, 1], [0.5, 0]])


def test_explicit_grid_without_tolerance_defaults_to_exact_union():
    obj = [("sim", i) for i in (5, 5, 8, 8)]
    aligned = align_results([0, 10, 30, 50], objects=obj, coordinates=[0, 2, 0, 1])
    np.testing.assert_allclose(aligned.values, [[0, np.nan, 10], [30, 50, np.nan]])
    assert aligned.objects == (("sim", 5), ("sim", 8))
    with pytest.raises(ValueError, match="duplicate"):
        align_results([1, 2], objects=["a", "a"], coordinates=[1, 1])


@pytest.mark.parametrize("prefer,expected", [("earlier", 1), ("later", 5), ("nearest", 1)])
def test_direction_and_tolerance(prefer, expected):
    data = align_results([1, 5], objects=[0, 0], coordinates=[1, 3], targets=[2], prefer=prefer, tolerance=1)
    assert data.values[0, 0] == expected
    gap = align_results([1, 5], objects=[0, 0], coordinates=[1, 3], targets=[2], prefer=prefer, tolerance=0.99)
    assert gap.reasons[0][0] == "outside_tolerance"
    assert np.isnan(gap.values[0, 0])


def test_jackknife_and_bootstrap_use_whole_objects_and_finite_denominators():
    a = align_results([1, 10, 3, 30, 8, 80], objects=[0, 0, 1, 1, 2, 2], coordinates=[0, 1] * 3)
    jack = stack_results(a, errors="jackknife")
    leave = np.array([5.5, 4.5, 2])
    np.testing.assert_allclose(jack.stderr[0, 0], np.sqrt(2 / 3 * np.sum((leave - leave.mean()) ** 2)))
    boot = stack_results(a, errors="bootstrap", seed=12, draws=101)
    rng = np.random.default_rng(12)
    expected = np.mean(np.array([1, 3, 8])[rng.integers(0, 3, (101, 3))], axis=1).std(ddof=1)
    np.testing.assert_allclose(boot.stderr[0], [expected, 10 * expected])
    one = stack_results(align_results([0, None]), errors="bootstrap")
    assert one.mean[0, 0] == 0 and np.isnan(one.stderr[0, 0])
    assert one.coverage[0, 0] == 0.5


def test_masked_column_preserves_units_and_missing_entries():
    column = np.ma.array([1.0, 5.0], mask=[False, True])
    column.units = SimArray(1.0, "Msol").units
    values = align_results(column).values
    np.testing.assert_allclose(values.in_units("Msol")[:, 0], [1.0, np.nan])


def test_implicit_union_uses_same_precision_as_coordinate_matching():
    aligned = align_results([1, 2], coordinates=[0.3, 0.1 + 0.2])
    np.testing.assert_array_equal(aligned.values, [[1], [2]])
    with pytest.raises(ValueError, match="increasing"):
        align_results([1, 2], coordinates=[0.3, 0.1 + 0.2], targets=[0.3, 0.1 + 0.2])


def test_masks_preserved_and_missing_units_fail():
    values = align_results([np.ma.array([[1.0, 2.0]], mask=[[1, 0]]), np.array([[2, 4]])])
    out = stack_results(values, errors="jackknife")
    np.testing.assert_array_equal(out.counts[0, 0, 0], [1, 2])
    np.testing.assert_allclose(out.stderr[0, 0, 0], [np.nan, 1])
    with pytest.raises(ValueError, match="units"):
        align_results([SimArray([1.0], "pc"), np.array([2])])
    with pytest.raises(ValueError, match="shape"):
        align_results([[1], [1, 2]])


def test_saved_radial_profiles_retain_source_refs_across_unobserved_time(tmp_path):
    bins = Bin1D("r", edges=[0, 6, 20]).with_active(["mass.sum"])
    with Database(tmp_path / "db") as db:
        sources = [
            db.register(write_snapshot(tmp_path / f"snap_{i}"), simulation="box", snapshot=str(i)) for i in range(3)
        ]
        db.study(objects=sources[:2], calculations={"profile": bins}).run()
        db.study(objects=sources, calculations={"profile": bins}).collect(missing="keep").save(tmp_path / "s.json")
    table = StudyTable.load(tmp_path / "s.json")
    aligned = align_results(
        table, label="profile", field="mass.sum", radial=True, coordinates=[1, 2, 3], objects=["A"] * 3
    )
    assert aligned.refs == tuple(r.cell("profile").ref for r in table)
    assert aligned.refs[0] is not None and aligned.refs[2] is None
    np.testing.assert_allclose(aligned.values.in_units("Msol")[0], [[1, 9], [1, 9], [np.nan, np.nan]])
    np.testing.assert_allclose(aligned.radial_edges.in_units("pc"), [0, 6000, 20000])
    assert aligned.reasons[0][2] is not None


@pytest.mark.parametrize(
    "opts",
    [
        {"coordinates": [1]},
        {"objects": [None, 1]},
        {"targets": [1, 1]},
        {"tolerance": -1},
        {"prefer": "random"},
        {"weight_field": "mass"},
    ],
)
def test_invalid_alignment(opts):
    with pytest.raises(ValueError):
        align_results([1, 2], **opts)
