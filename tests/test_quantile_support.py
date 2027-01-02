"""Pair masks and discrete jumps for sorted and histogram percentile queries."""

import itertools
from fractions import Fraction

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.bins.statistics import bucketed_weighted_percentiles, weighted_percentiles
from pynbodyext.properties import ParamContain, WindProfile


@pytest.mark.parametrize("hidden", [1.0, 1000.0, -50.0, np.nan, np.inf])
@pytest.mark.parametrize("mask_value", [False, True])
def test_masks_remove_pairs_before_validation_and_sorting(hidden, mask_value):
    missing = np.array([False, False, True])
    values = np.ma.array([0.0, 10.0, hidden if mask_value else 20.0], mask=missing if mask_value else False)
    weights = np.ma.array([1.0, 1.0, -5.0 if mask_value else hidden], mask=False if mask_value else missing)
    assert weighted_percentiles(values, weights, 50) == 5
    assert weighted_percentiles(values, weights, 50, method="inverted_cdf") == 0
    np.testing.assert_allclose(
        bucketed_weighted_percentiles(values, weights, 50, sample_of=[0, 0, 0], samples=2), [5, np.nan]
    )
    with pytest.raises(ValueError, match="nonnegative"):
        weighted_percentiles([0.0, 10.0], [1.0, -1.0], 50, method="inverted_cdf")


def test_masks_preserve_segment_and_row_membership():
    values = np.ma.array([[1.0, 3.0, 17.0], [4.0, 6.0, 7.0]], mask=[[False, False, True], [True, True, False]])
    weights = np.ma.array(np.ones((2, 3)), mask=[[False, False, False], [False, False, True]])
    for method, expected in [("legacy", 2.0), ("inverted_cdf", 1.0)]:
        np.testing.assert_allclose(weighted_percentiles(values, weights, 50, method=method), [expected, np.nan])
        np.testing.assert_allclose(
            weighted_percentiles(values.ravel(), weights.ravel(), 50, segments=[3, 0, 3], method=method),
            [expected, np.nan, np.nan],
        )
    np.testing.assert_allclose(
        bucketed_weighted_percentiles(values.T.ravel(), weights.T.ravel(), 50, sample_of=[0, 1] * 3, samples=2),
        [2, np.nan],
    )


@pytest.mark.parametrize("address", ["segments", "sample_of"])
def test_missing_segment_or_sample_identity_is_invalid(address):
    with pytest.raises(ValueError, match="mask"):
        if address == "segments":
            weighted_percentiles([1, 2], [1, 1], 50, segments=np.ma.array([2], mask=True))
        else:
            bucketed_weighted_percentiles(
                [1, 2], [1, 1], 50, sample_of=np.ma.array([0, 0], mask=[False, True]), samples=1
            )


@pytest.mark.parametrize(
    "weights,expected",
    [
        ([2**53, 2**53, 0], 0.0),
        ([2**53, 2**53, 1], 10.0),
        ([2**53, 2**53, 2], 10.0),
        ([2**53, 2**53 + 1, 0], 10.0),
        ([2**53 + 1, 2**53, 1], 0.0),
        ([1e308, 1e308, np.nextafter(0.0, 1.0)], 10.0),
        ([0.5, 0.5, 1e-32], 10.0),
    ],
)
def test_inverse_cdf_compares_original_weights(weights, expected):
    for perm in itertools.permutations(range(3)):
        order = list(perm)
        result = weighted_percentiles(
            np.array([0.0, 10.0, 20.0])[order], np.array(weights)[order], 50, method="inverted_cdf"
        )
        assert result == expected


def test_near_jumps_match_exact_percentage_for_each_segment():
    levels = [25.0, np.nextafter(50.0, 0.0), 50.0, np.nextafter(50.0, 100.0), 75.0]
    rows = np.array([[1.0, 1.0, 1.0, 1.0, 2**-60], [0.25, 0.75, 2**-60, 0.0, 0.0], [1.0, 2**-55, 2**-54, 1.0, 0.001]])
    for q in levels:
        expected = []
        for row in rows:
            mass = list(map(Fraction, row))
            target = Fraction(q) * sum(mass) / 100
            expected.append(next(i for i in range(len(row)) if sum(mass[: i + 1]) >= target))
        values = np.broadcast_to(np.arange(5.0), rows.shape)
        np.testing.assert_array_equal(weighted_percentiles(values, rows, q, method="inverted_cdf"), expected)


def test_particle_query_and_containment_share_the_discrete_definition():
    sim = pynbody.new(dm=3)
    sim["pos"] = SimArray([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]], "kpc")
    sim["mass"] = SimArray([float(2**53), float(2**53), 1.0], "Msol")
    axis = Bin1D("x", edges=[0, 21])
    request = axis.with_active(["x.icdf50@mass"])
    np.testing.assert_array_equal(request(sim)["x.icdf50@mass"], [10.0])
    calc = ParamContain(0.5, cal_key="x", method="inverted_cdf")
    assert CalculatorBase.from_key(calc.signature_key)(sim) == 10.0
    assert calc.signature_version == 1
    assert request.to_signature().payload["bin_query_version"] == 4
    assert axis.with_active(["x.p50@mass"]).to_signature().payload["bin_query_version"] == 2


def test_integer_weights_survive_direct_and_batched_particle_selection():
    sim = pynbody.new(dm=3)
    sim["pos"] = SimArray([[0.0, 0, 0], [10.0, 0, 0], [20.0, 0, 0]], "kpc")
    sim["labels"] = SimArray(np.array([2**53, 2**53 + 1, 0], dtype=np.uint64), "1")
    axis = Bin1D("x", edges=[0, 21])
    key = "x.abs.ICDF50.0@labels"
    batch = axis.with_active([key, "x.abs.mean@labels"])
    assert batch.to_signature().payload["bin_query_version"] == 4
    for grid in (axis(sim), batch(sim)):
        np.testing.assert_array_equal(grid[key], [10.0])
    assert ParamContain(0.5, cal_key="x", parameter="labels", method="inverted_cdf")(sim) == 10.0


@pytest.mark.parametrize("parts", [3, 10, 13])
def test_equal_splits_are_local_to_one_coordinate(parts):
    x = [0.0] + [10.0] * parts
    w = [1.0] + [1.0 / parts] * parts
    assert weighted_percentiles(x, w, 50, method="inverted_cdf") == 0.0
    assert weighted_percentiles(x, w, np.nextafter(50.0, 100.0), method="inverted_cdf") == 10.0
    assert weighted_percentiles(x + [20.0], w + [1e-30], 50, method="inverted_cdf") == 10.0
    assert weighted_percentiles([0.0, 10.0, 10.0], [1.0, 1.0, 1e-30], 50, method="inverted_cdf") == 10.0


@pytest.mark.parametrize("method", ["interpolated", "inverted_cdf"])
def test_wind_percentiles_use_the_class_revision(method):
    node = WindProfile([0.0, 1.0], percentile_method=method)
    assert node.to_signature().payload["version"] == 4
    assert CalculatorBase.from_key(node.signature_key).signature_key == node.signature_key


def test_optical_depth_median_crosses_a_gap_when_the_tail_is_positive():
    from pynbodyext.properties import sightline_absorption

    for tail, expected in [(0.0, 1.0), (1.0, 2.0)]:
        ray = {"velocity_edges": np.arange(5.0), "velocity_column": [2.0**53, 0.0, 2.0**53, tail]}
        result = sightline_absorption(
            ray, rest_wavelength=5000.0, integrated_cross_section=1e-16, weight="optical_depth"
        )
        assert result["velocity_percentiles"][1] == expected
