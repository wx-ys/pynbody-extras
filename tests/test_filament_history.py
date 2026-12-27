"""Multi-epoch graph correspondence with explicit gaps and saved receipts."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from test_branch_study import branch

from pynbodyext import Database, StudyTable
from pynbodyext.calculate import Bin1D
from pynbodyext.properties import FilamentSkeleton, ParticleDeposit, filament_graph, filament_history, match_filaments


def test_fixed_reference_does_not_propagate_ambiguity_or_drift():
    ref = filament_graph([[0, 0], [10, 0]], [[0, 1]])
    reverse = filament_graph([[10, 0.25], [0, 0.25]], [[0, 1]])
    split = filament_graph([[0, 0], [5, 0], [5, 0], [10, 0]], [[0, 1], [2, 3]])
    distant = filament_graph([[1, 9], [5, 9]], [[0, 1]])
    mapping = {101: ref, 102: split, 103: distant, 104: reverse, 100: None}
    h = filament_history(mapping, tolerance=0.4, reference=101)
    assert h["snapshots"] == (100, 101, 102, 103, 104)
    assert h["reasons"] == ("missing", None, "ambiguous", "unmatched", None)
    np.testing.assert_array_equal(h["branch"], [-1, 0, -1, -1, 0])
    np.testing.assert_array_equal(h["reversed"], [False, False, False, False, True])
    np.testing.assert_allclose(h["length"], [np.nan, 10, np.nan, np.nan, 10])
    np.testing.assert_allclose(h["offset"][-1], [0, 0.25], atol=1e-12)
    assert h["candidate_count"][2] == 2
    loose = filament_history(mapping, tolerance=0.4, reference=101, policy="best")
    assert loose["branch"][2] in (0, 1)
    merge = filament_history({1: split, 2: ref}, reference=1, tolerance=0.4)
    assert merge["reasons"][1] == "ambiguous"
    with pytest.raises(ValueError, match="reference"):
        filament_history(mapping, tolerance=0.4, reference=100)


def test_crossing_does_not_count_as_alignment_even_with_generous_radius():
    a = filament_graph([[0, 0], [2, 0]], [[0, 1]])
    b = filament_graph([[1, -1], [1, 1]], [[0, 1]])
    x = match_filaments(a, b, 2)
    assert x["match"][0] == -1
    assert x["pairs"]["alignment"][0] == 0


def test_study_history_keeps_receipts_after_closing_database(tmp_path):
    def load_line(path):
        sim = pynbody.load(path)
        sim["pos"] = SimArray(np.column_stack([np.arange(len(sim)) + 0.5, np.full((len(sim), 2), 0.5)]), "kpc")
        return sim

    with Database(tmp_path / "filaments.sqlite") as db:
        tree = branch(db, tmp_path)
        db.bind_loader("default", load_line)
        bins = Bin1D("x", edges=np.arange(11)) @ Bin1D("y", edges=[0, 1])
        calc = FilamentSkeleton(0.01, source=ParticleDeposit(bins))
        table = tree.study(calculations={"spines": calc}).run()
        receipt = table.timeline.cell((93, 8), "spines").ref
        table.save(tmp_path / "spines.json")
    restored = StudyTable.load(tmp_path / "spines.json")
    h = filament_history(restored, "spines", reference=93, tolerance=1.0)
    assert h["snapshots"] == (93, 95, 96, 97, 99)
    assert h["reasons"] == (None, "unknown_membership", "unregistered_subhalo", "unbound_catalogue", None)
    assert receipt is not None and h["refs"][0] == receipt


def test_landmark_cut_accepts_reversed_ends_and_rejects_spine_only_or_multisaddle():
    def graph(x, labels):
        return filament_graph([[a, 0] for a in x], [[i, i + 1] for i in range(len(x) - 1)], critical=labels)

    labels = ["maximum", "saddle", "maximum"]
    a = graph([0, 2, 10], labels)
    b = graph([10.25, 2.25, 0.25], labels)
    misplaced = graph([0, 6, 10], labels)
    absent = graph([0, 2, 10], None)
    double = graph([0, 2, 8, 10], ["maximum", "saddle", "saddle", "maximum"])
    out = match_filaments(a, b, 1, landmark_tolerance="300 pc")
    assert out["reversed"][0] and out["mutual"][0]
    np.testing.assert_allclose(out["node_distance"], [[0.25, 0.25]])
    np.testing.assert_allclose(out["saddle_distance"], [0.25])
    for other in (misplaced, absent, double):
        assert match_filaments(a, other, 1)["match"][0] == 0
        result = match_filaments(a, other, 1, landmark_tolerance=1)
        assert result["match"][0] == -1 and not result["pairs"]["eligible"][0]
    h = filament_history({1: a, 2: b, 3: misplaced}, reference=1, tolerance=1, landmark_tolerance=0.3)
    assert h["branch"].tolist() == [0, 0, -1]
    with pytest.raises(ValueError, match="landmark_tolerance"):
        filament_history({1: a}, reference=1, tolerance=1, landmark_tolerance=0)


def test_landmark_distances_use_periodic_images_and_empty_graph_shapes():
    a = filament_graph(
        [[8, 0], [9, 0], [1, 0]], [[0, 1], [1, 2]], critical=["maximum", "saddle", "maximum"], boxsize=10
    )
    b = filament_graph(
        [[-2, 0.1], [-1, 0.1], [1, 0.1]], [[0, 1], [1, 2]], critical=["maximum", "saddle", "maximum"], boxsize=10
    )
    q = match_filaments(a, b, 0.2, landmark_tolerance=0.2)
    np.testing.assert_allclose(q["node_distance"], [[0.1, 0.1]])
    np.testing.assert_allclose(q["saddle_distance"], 0.1)
    empty = filament_graph(np.empty((0, 2)), [], boxsize=10)
    r = match_filaments(empty, b, 0.2, landmark_tolerance=1)
    assert r["node_distance"].shape == (0, 2) and r["saddle_distance"].shape == (0,)


def test_history_compares_physical_units_after_graph_conversion():
    g = filament_graph([[0, 0], [3, 4]], [[0, 1]])
    h = {**g, "length": g["length"].in_units("pc"), "vertices": g["vertices"].in_units("pc")}
    for snap in (1, 2):
        q = filament_history({1: g, 2: h}, reference=snap, tolerance=0.1)
        np.testing.assert_allclose(q["length"].in_units("kpc"), [5, 5])
        np.testing.assert_allclose(q["coverage"], 1)


def test_multibatch_match_aggregation_and_nonreciprocal_gap():
    g = filament_graph([[0, 0], [10, 0], [0, 0.25], [10, 0.25]], [[0, 1], [2, 3]])
    h = filament_graph([[0, 0.23], [10, 0.23]], [[0, 1]])
    q = match_filaments(g, h, 0.3, spacing=0.001)
    assert q["mutual"].tolist() == [False, True]
    np.testing.assert_allclose(q["offset"], [[0, 0.23], [0, -0.02]], atol=1e-13)
    np.testing.assert_allclose(q["coverage"], 1, atol=1e-12)
    out = filament_history({1: g, 2: h}, reference=1, branch=0, policy="mutual", tolerance=0.3)
    assert out["reasons"] == (None, "nonreciprocal") and out["branch"][1] == -1


@pytest.mark.parametrize("spacing", [10.0 / 2047, 0.001])
def test_complete_probe_coverage_accepts_its_own_graph_at_an_exact_cut(spacing):
    g = filament_graph([[0, 0], [10, 0]], [[0, 1]])
    m = match_filaments(g, g, 0.3, spacing=spacing, min_coverage=1, min_alignment=1)
    np.testing.assert_array_equal(m["match"], [0])
    np.testing.assert_array_equal(m["coverage"], [[1.0, 1.0]])
    assert m["mutual"][0]


@pytest.mark.parametrize("other_offset", [0.2, -0.1])
def test_full_coverage_tie_uses_distance_then_id_under_retessellation(other_offset):
    ref = filament_graph([[0, 0], [10, 0]], [[0, 1]])
    for count in (2, 9, 50, 123):
        first = np.column_stack((np.linspace(0, 10, count + 1), np.full(count + 1, 0.1)))
        points = np.vstack((first, [[0, other_offset], [10, other_offset]]))
        target = filament_graph(points, [[j, j + 1] for j in range(count)] + [[count + 1, count + 2]])
        result = match_filaments(ref, target, 0.3, spacing=0.015)
        assert result["candidate_count"][0] == 2
        assert result["match"][0] == 0
        np.testing.assert_array_equal(result["pairs"]["coverage"], np.ones((2, 2)))
        np.testing.assert_allclose(result["offset"], [[0, 0.1]], atol=1e-12)


def test_dense_match_projection_batches_preserve_all_competitors(monkeypatch):
    from pynbodyext.kernels import filament_matching as matching

    # Every target midpoint lies in the search ball for every probe.
    source = filament_graph([[0, 0], [1, 0]], [[0, 1]])
    y = np.linspace(0.05, 0.25, 129)
    points = np.column_stack((np.tile([0.0, 1.0], len(y)), np.repeat(y, 2)))
    target = filament_graph(points, np.arange(len(points)).reshape(-1, 2))
    sizes = []
    project = matching._project

    def inspect(q, *args):
        sizes.append(len(q))
        return project(q, *args)

    monkeypatch.setattr(matching, "_project", inspect)
    result = match_filaments(source, target, 0.5, spacing=1 / 1024)
    assert max(sizes) <= 65536
    assert result["candidate_count"][0] == len(y)
    np.testing.assert_array_equal(result["match"], [0])
    np.testing.assert_allclose(result["pairs"]["distance"], y, atol=1e-12)


def test_matching_uses_the_same_tangent_as_a_distance_query_at_a_shared_corner():
    from pynbodyext.properties import filament_distance

    ref = filament_graph([[0.4, -0.1], [0.6, -0.1]], [[0, 1]])
    target = filament_graph([[0, 0], [0.4, 0], [0.4, 0.5]], [[0, 1], [1, 2]])
    # Both incident links project to the corner. The first points along +x.
    nearest = filament_distance(target, [0.5, -0.1])
    np.testing.assert_allclose(nearest["tangent"], [1.0, 0.0])
    q = match_filaments(ref, target, 1.0, spacing=1.0)
    # One forward probe weighs 0.2 and the first reverse probe weighs 0.4.
    # The perpendicular reverse probe weighs 0.5 and contributes zero alignment.
    np.testing.assert_allclose(q["pairs"]["alignment"], [0.6 / 1.1])
    np.testing.assert_array_equal(q["match"], [0])


def test_partial_coverage_uses_physical_length_even_with_unequal_probe_weights():
    a = filament_graph([[0, 0], [0.01, 0], [10, 0]], [[0, 1], [1, 2]])
    b = filament_graph([[0, 0], [0.01, 0]], [[0, 1]])
    m = match_filaments(a, b, 0.02, spacing=20, min_coverage=0)
    np.testing.assert_allclose(m["coverage"], [[0.001, 1.0]])
