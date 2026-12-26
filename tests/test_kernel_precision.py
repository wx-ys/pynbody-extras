"""Regressions for ordering, group reductions and sample boundaries."""

import numpy as np
import pytest
from pynbody.array import SimArray
from pynbody.sph.kernels import CubicSplineKernel

from pynbodyext.calculate import Bin1D, BinAxis
from pynbodyext.kernels.grids import kernel_weights
from pynbodyext.kernels.moments import grouped_dispersion, grouped_mean
from pynbodyext.kernels.weighted_quantiles import bucketed_weighted_percentiles, weighted_percentiles
from pynbodyext.properties import (
    XRayObservation,
    chunked_profile,
    neighbour_environment,
    observation_geometry,
    zoom_contamination,
)


@pytest.mark.parametrize(
    "values,weights,level,expected",
    [([-1e308, 1e308], [1, 1], 50, 0), ([2, 4], [5e-324] * 2, 50, 3), ([2, 4], [1, 1e-8], 37, 2.74)],
)
def test_interpolation_avoids_intermediate_overflow_and_underflow(values, weights, level, expected):
    with np.errstate(over="raise", invalid="raise"):
        actual = bucketed_weighted_percentiles(values, weights, level, sample_of=[0, 0], samples=1)
    np.testing.assert_allclose(actual, [expected], rtol=1e-12)


@pytest.mark.parametrize("ids,level", [([0, -1], 50), ([0, 0.9], 50), ([0, 0], 101), ([0, 0], np.nan)])
def test_bucketed_validates_before_constant_shortcut(ids, level):
    with pytest.raises(ValueError):
        bucketed_weighted_percentiles([1, 1], [1, 1], level, sample_of=ids, samples=2)


def test_segment_lengths_cannot_be_truncated():
    with pytest.raises(ValueError, match="segments"):
        weighted_percentiles([1, 3], [1, 1], 50, segments=[1.5, 1.5])


def test_unsigned_samples_preserve_adjacent_signed_bounds():
    e = np.arange(2**53, 2**53 + 3, dtype=np.int64)
    labels, valid = BinAxis("id", "id", e[:-1], e[1:]).assign(e.astype(np.uint64))
    np.testing.assert_array_equal(labels, [0, 1, 1])
    assert valid.all()


def test_kernel_weight_outside_support_is_zero_before_table_lookup():
    with np.errstate(invalid="raise"):
        result = kernel_weights(np.array([1e12]), np.ones(1), CubicSplineKernel())
    assert result[0] == 0


def test_grouped_mean_scales_weights_independently():
    bins = np.array([0, 1, 0])
    result = grouped_mean(np.array([1.0, 4.0, 3.0]), bins, np.array([1e308, 1.0, 1e308]), 2)
    np.testing.assert_allclose(result, [2.0, 4.0])


def test_grouped_dispersion_scales_before_squaring():
    result = grouped_dispersion(np.array([-1e308, 1e308]), np.array([0, 0]), None, 1)
    np.testing.assert_allclose(result, [1e308])


def test_neighbour_selection_cannot_mix_mask_and_row_numbers():
    with pytest.raises(ValueError, match="targets"):
        neighbour_environment([[0, 0, 0], [1, 0, 0]], [1, 2], boxsize=5, radius=2, targets=[False, 1])


def test_neighbour_mass_rank_is_strict_for_int64():
    env = neighbour_environment([[0, 0, 0], [1, 0, 0]], [2**53, 2**53 + 1], boxsize=5, radius=2, orders=[1])
    assert env.nearest_more_massive == (1, None)


def test_mask_container_preserves_underlying_units():
    radii = np.ma.array(SimArray([1000.0, 0.0], "pc"), mask=False)
    result = zoom_contamination(radii, [2, 3], [True, False], [0, 2])
    np.testing.assert_allclose(result.low_mass, [2])


def test_nested_units_cannot_disappear_from_observation_center():
    geo = observation_geometry(0, luminosity_distance=10)
    with pytest.raises(ValueError, match="whole array"):
        XRayObservation(geo, source=Bin1D("x", 0, 1, 1), center=(SimArray(500.0, "pc"),) * 2)


def test_chunk_columns_require_one_unit_per_array():
    data = {"x": [0.5, 0.6], "v": [SimArray(1000.0, "pc"), SimArray(2.0, "kpc")], "w": [1, 1]}
    with pytest.raises(ValueError, match="whole array"):
        chunked_profile([data], {"x": [0, 1]}, ["v"], weight_field="w")
