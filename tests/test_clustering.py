"""Periodic weighted counts and finite-volume neighbour statistics."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties.clustering import neighbour_red_fraction, periodic_correlation


def test_cross_catalogues_do_not_use_row_number_as_identity():
    a = [[1, 0, 0], [5, 0, 0]]
    b = [[1.1, 0, 0], [5.1, 0, 0]]
    for other in (b, b[::-1]):
        result = periodic_correlation(a, [0, 0.5], boxsize=10, other=other)
        assert result.count[0] == 2 and result.total_weight == 4
        assert result.expected[0] == pytest.approx(4 * np.pi / 6000)
    top = 2**64 - 1
    shared = periodic_correlation(a, [0, 0.5], boxsize=10, other=b[::-1], ids=[top, 1], other_ids=[2, top])
    assert shared.count[0] == 1 and shared.total_weight == 3


def test_auto_unordered_edges_zero_and_units():
    pos = SimArray([[0, 0, 0], [0, 0, 0], [9, 0, 0], [5, 0, 0]], "kpc")
    out = periodic_correlation(pos, SimArray([0, 1000, 5000], "pc"), boxsize="10 kpc", weights=[1, 2, 3, 4])
    np.testing.assert_equal(out.count, [1, 5])
    np.testing.assert_equal(out.pair_weight, [2, 33])
    np.testing.assert_allclose(out.edges.in_units("pc"), [0, 1000, 5000])
    assert out.total_weight == 35
    one = periodic_correlation(pos[:1], [0, 1], boxsize=10)
    assert one.total_weight == 0 and np.isnan(one.xi[0])
    red = neighbour_red_fraction(pos[:2], [True, False], [0, 1], boxsize=10)
    assert red.fraction[0] == 0.5 and red.pair_weight[0] == 2


def test_cosmological_cube_resolves_physical_edges_and_secondaries():
    sim = pynbody.new(dm=2)
    sim.properties.update(a=0.25, h=0.5)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [1, 9]
    result = periodic_correlation(
        sim["pos"], SimArray([0, 500, 1000], "pc"), boxsize="5 kpc", other=SimArray([[0, 0, 0]], "kpc")
    )
    np.testing.assert_array_equal(result.count, [0, 2])
    np.testing.assert_allclose(result.edges.in_units("pc"), [0, 500, 1000])


def test_direct_3d_weighted_counts_and_spatial_jackknife():
    rng = np.random.default_rng(308)
    x = rng.uniform(-1, 11, (48, 3))
    y = rng.uniform(0, 10, (72, 3))
    w = rng.uniform(0, 3, len(x))
    v = rng.uniform(0, 3, len(y))
    red = v > 1
    edges = np.array([0, 2, 4, 5])
    options = {
        "boxsize": 10,
        "other": y,
        "ids": np.arange(len(x)),
        "other_ids": np.arange(len(y)),
        "weights": w,
        "other_weights": v,
    }
    corr = periodic_correlation(x, edges, **options)
    sample = neighbour_red_fraction(x, red, edges, divisions=2, **options)
    delta = x[:, None] - y
    radius = np.linalg.norm(delta - 10 * np.rint(delta / 10), axis=-1)
    weight = w[:, None] * v
    keep = np.arange(len(x))[:, None] != np.arange(len(y))
    expected = weight[keep].sum() * np.diff(edges**3) * 4 * np.pi / 3000
    np.testing.assert_allclose(corr.total_weight, weight[keep].sum(), rtol=2e-14)
    np.testing.assert_equal(corr.count, np.histogram(radius[keep], edges)[0])

    def totals(mask):
        return np.histogram(radius[mask], edges, weights=weight[mask])[0]

    counts = totals(keep)
    np.testing.assert_allclose(corr.pair_weight, counts, rtol=3e-14)
    np.testing.assert_allclose(corr.expected, expected, rtol=2e-14)
    np.testing.assert_allclose(corr.xi, counts / expected - 1, atol=5e-14)
    np.testing.assert_allclose(sample.fraction, totals(keep & red) / counts, rtol=4e-14)

    def region(z):
        return ((z % 10) >= 5) @ np.array([4, 2, 1])

    draws = []
    for i in range(8):
        mask = keep & (region(x)[:, None] != i) & (region(y) != i)
        draws.append(totals(mask & red) / totals(mask))
    np.testing.assert_allclose(sample.jackknife, draws, rtol=4e-14)
    np.testing.assert_allclose(sample.error, np.std(draws, axis=0) * np.sqrt(7), atol=3e-14)


def test_empty_jackknife_is_unavailable_and_weight_normalization_avoids_cancellation():
    x = [[0, 0, 0], [1, 0, 0]]
    res = neighbour_red_fraction(x, [False, True], [0, 2], divisions=2, boxsize=10)
    assert np.isnan(res.jackknife[0, 0]) and np.isnan(res.error[0])
    corr = periodic_correlation(x, [0, 2], weights=[1e20, 1], boxsize=10)
    assert corr.total_weight == 1e20


@pytest.mark.parametrize(
    "bad",
    [
        {"edges": [0, 5.1]},
        {"edges": [-1, 2]},
        {"edges": [0, 2, 2]},
        {"weights": [-1]},
        {"ids": [0], "other": [[1, 0, 0]]},
        {"other_ids": [1]},
        {"boxsize": 0},
        {"weights": [np.nan]},
        {"positions": SimArray([[1, 0, 0]], "Msol")},
        {"other": [[np.nan, 0, 0]]},
    ],
)
def test_invalid_correlation(bad):
    kwargs = {"positions": [[1, 0, 0]], "edges": [0, 1], "boxsize": 10}
    with pytest.raises(ValueError):
        periodic_correlation(**(kwargs | bad))


@pytest.mark.parametrize(
    "bad", [{"divisions": True}, {"divisions": 1}, {"red": [1]}, {"red": np.ma.array([True], mask=True)}]
)
def test_invalid_red_fraction(bad):
    kwargs = {"positions": [[1, 0, 0]], "red": [True], "edges": [0, 1], "boxsize": 10}
    with pytest.raises(ValueError):
        neighbour_red_fraction(**(kwargs | bad))
