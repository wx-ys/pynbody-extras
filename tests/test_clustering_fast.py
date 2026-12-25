"""Blockwise periodic pair reductions retain catalogue identity and jackknife masks."""

import numpy as np
import pytest

from pynbodyext.analysis.catalogues import clustering


def test_wrapped_coordinates_are_borrowed_and_wrapping_never_writes_through():
    positions = (np.arange(24.0) / 24).reshape(4, 6)[:, ::2]
    positions.flags.writeable = False
    assert np.shares_memory(clustering._coordinates(positions, 1.0, positions), positions)
    outside = np.array([[1.0, -0.5, -np.nextafter(0.0, 1.0)]])
    original = outside.copy()
    wrapped = clustering._coordinates(outside, 1.0, outside)
    np.testing.assert_array_equal(wrapped, [[0.0, 0.5, 0.0]])
    np.testing.assert_array_equal(outside, original)


def test_jackknife_reuses_the_pairs_of_a_single_query(monkeypatch):
    rng = np.random.default_rng(194)
    x = rng.random((96, 3))
    flags = rng.random(len(x)) > 0.5
    counts = []
    bin_calls = []
    assign = clustering.SampleAxis.assign
    bincount = np.bincount

    def record(axis, distances):
        counts.append(len(distances))
        return assign(axis, distances)

    def track(*args, **kwargs):
        bin_calls.append(1)
        return bincount(*args, **kwargs)

    monkeypatch.setattr(clustering.SampleAxis, "assign", record)
    monkeypatch.setattr(np, "bincount", track)
    result = clustering.neighbour_red_fraction(x, flags, [0, 0.2, 0.5], boxsize=1, divisions=4)
    assert result.jackknife.shape == (64, 2)
    assert len(counts) == 1
    assert len(bin_calls) < 10


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_blocks_match_explicit_region_deletions(monkeypatch, cross, weighted):
    rng = np.random.default_rng(357)
    x = rng.integers(-12, 12, size=(47, 3)).astype(float)
    x[:5] = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [-2, 0, 0], [4, 0, 0]]
    y = x[::-1] if cross else x
    ids = np.arange(len(x))
    other_ids = ids[::-1] if cross else ids
    flags = rng.random(len(y)) < 0.7
    a = rng.integers(0, 9, size=len(x)) if weighted else np.ones(len(x))
    b = a[::-1] if cross else a
    for data in (x, flags, a):
        data.flags.writeable = False
    kwargs = {"ids": ids, "weights": a if weighted else None, "boxsize": 8}
    if cross:
        kwargs.update(other=y, other_ids=other_ids, other_weights=b if weighted else None)
    edges = np.array([0, 1, 2, 3, 4])
    # Include both multi-row batches and rows that can exceed a batch by themselves.
    monkeypatch.setattr(clustering, "_PAIR_BUDGET", 39)
    frac = clustering.neighbour_red_fraction(x, flags, edges, divisions=2, **kwargs)
    corr = clustering.periodic_correlation(x, edges, **kwargs)
    delta = x[:, None] - y
    distance = np.hypot.reduce(delta - 8 * np.rint(delta / 8), axis=-1)
    weight = a[:, None] * b
    keep = ids[:, None] != other_ids
    mask = keep if cross else ids[:, None] < other_ids
    np.testing.assert_array_equal(corr.count, np.histogram(distance[mask], edges)[0])
    np.testing.assert_array_equal(corr.pair_weight, np.histogram(distance[mask], edges, weights=weight[mask])[0])

    def regions(pos):
        return (pos % 8 >= 4) @ np.array([4, 2, 1])

    def totals(valid):
        return np.histogram(distance[valid], edges, weights=weight[valid])[0]

    np.testing.assert_array_equal(frac.pair_weight, totals(keep))
    np.testing.assert_array_equal(frac.red_weight, totals(keep & flags))
    for r in range(8):
        valid = keep & (regions(x)[:, None] != r) & (regions(y) != r)
        with np.errstate(invalid="ignore"):
            expected = totals(valid & flags) / totals(valid)
        np.testing.assert_array_equal(frac.jackknife[r], expected)


def test_omission_of_dominant_weight_does_not_erase_the_rest():
    x = np.array([[0.0, 0, 0], [7.0, 0, 0]])
    y = np.array([[1.0, 0, 0], [7.0, 0, 0], [9.0, 0, 0]])
    result = clustering.neighbour_red_fraction(
        x,
        [False, True, False],
        [0, 5],
        boxsize=10,
        other=y,
        weights=[1e80, 1.0],
        other_weights=[1e80, 1.0, 3.0],
        divisions=2,
    )
    assert result.jackknife[0, 0] == 0.25
    assert result.jackknife[4, 0] == 0.0


@pytest.mark.parametrize("primary, secondary", [(0, 0), (3, 0), (0, 2)])
def test_empty_catalogues(primary, secondary):
    x = np.zeros((primary, 3))
    y = np.zeros((secondary, 3))
    res = clustering.neighbour_red_fraction(x, np.zeros(secondary, dtype=bool), [0, 1], boxsize=2, other=y, divisions=2)
    assert np.isnan(res.error).all()
    assert np.isnan(res.jackknife).all()
    np.testing.assert_array_equal(res.pair_weight, [0])
    np.testing.assert_array_equal(clustering.periodic_correlation(x, [0, 1], boxsize=2, other=y).count, [0])
