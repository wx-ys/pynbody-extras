"""Numerical contracts for ordinary per-bin dispersions and cumulative mass."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins.statistics import Dispersion


@pytest.mark.parametrize(("offset", "step"), [(1e8, 1.0), (0.0, 1e-6), (1e16, 2.0)])
@pytest.mark.parametrize("weighted", [False, True])
def test_dispersion_preserves_small_spreads_in_each_bin(offset, step, weighted):
    sim = pynbody.new(dm=4)
    sim["r"] = np.array([0.5, 2.5, 0.5, 2.5])
    sim["vz"] = SimArray([offset, 3.0, offset + step, 5.0], "km s**-1")
    sim["mass"] = SimArray([1.0, 0.0, 3.0, 1.0], "Msol")
    bins = Bin1D("r", vmin=0, vmax=3, nbins=3)(sim)

    expected = step * np.sqrt(3) / 4 if weighted else step / 2
    result = bins["vz.disp@mass" if weighted else "vz.disp"]
    np.testing.assert_allclose(result, [expected, np.nan, 0.0 if weighted else 1.0], rtol=1e-12)
    assert result.units == sim["vz"].units

    weights = np.array([1.0, 3.0]) if weighted else None
    scalar = Dispersion("disp")(np.array([offset, offset + step]), weights)
    np.testing.assert_allclose(scalar, expected, rtol=1e-12)


def test_dispersion_is_invariant_under_a_velocity_unit_change():
    sim = pynbody.new(dm=2)
    sim["r"] = np.array([0.5, 0.5])
    sim["vz"] = SimArray([0.0, 100.0], "km s**-1")
    profile = Bin1D("r", vmin=0, vmax=1, nbins=1)
    expected = profile(sim)["vz.disp"]
    sim["vel"].convert_units("kpc yr**-1")
    np.testing.assert_allclose(profile(sim)["vz.disp"].in_units("km s**-1"), expected)


def test_weighted_dispersion_is_exactly_zero_for_a_constant_field():
    values = np.full(77, 1e8)
    weights = np.arange(1, 78) / 77
    statistic = Dispersion("disp")
    assert statistic(values, weights) == 0
    assert statistic.vectorized_call(values, np.zeros(len(values), dtype=int), weights, 1)[0] == 0


def test_a_distant_zero_weight_sample_cannot_set_the_velocity_origin():
    values = np.array([-1e20, 2.0, 3.0, 1e20])
    weights = np.array([0.0, 1.0, 1.0, 0.0])
    statistic = Dispersion("disp")
    assert statistic(values, weights) == 0.5
    assert statistic.vectorized_call(values, np.zeros(len(values), dtype=int), weights, 1)[0] == 0.5


@pytest.mark.parametrize(
    ("values", "weights"),
    [
        ([], []),
        ([2.0, 3.0], [0.0, 0.0]),
        ([2.0, 3.0], [1.0, -1.0]),
        ([2.0, np.nan], [1.0, 1.0]),
        ([2.0, np.inf], [1.0, 1.0]),
        ([2.0, 3.0], [np.inf, 1.0]),
    ],
)
def test_undefined_dispersion_stays_nan(values, weights):
    statistic = Dispersion("disp")
    values, weights = np.array(values), np.array(weights)
    with np.errstate(all="raise"):
        assert np.isnan(statistic(values, weights))
        assert np.isnan(statistic.vectorized_call(values, np.zeros(len(values), dtype=int), weights, 1)[0])


@pytest.mark.parametrize("axis", ["r", "rxy", "distance"])
def test_enclosed_mass_counts_empty_shells_as_zero_without_changing_shell_sums(axis):
    sim = pynbody.new(dm=2)
    sim[axis] = np.array([1.5, 3.5])
    sim["mass"] = SimArray([2.0, 3.0], "Msol")
    bins = Bin1D(axis, vmin=0, vmax=5, nbins=5)(sim)

    enclosed = bins["enclosed_mass"]
    np.testing.assert_array_equal(enclosed, [0, 2, 2, 5, 5])
    assert enclosed.units == sim["mass"].units
    np.testing.assert_array_equal(bins["mass.sum"], [np.nan, 2, np.nan, 3, np.nan])


def test_enclosed_mass_propagates_a_nonfinite_particle_only_from_its_own_shell_onward():
    sim = pynbody.new(gas=2, dm=1)
    sim["r"] = np.array([0.5, 2.5, 1.5])
    sim["mass"] = SimArray([2.0, np.nan, 1.0], "Msol")
    bins = Bin1D("r", vmin=0, vmax=4, nbins=4)(sim)

    np.testing.assert_array_equal(bins["enclosed_mass"], [2, 3, np.nan, np.nan])
    np.testing.assert_array_equal(bins.gas["enclosed_mass"], [2, 2, np.nan, np.nan])
