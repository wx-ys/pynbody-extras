"""Independent reference values for catalogue selection and reductions."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.analysis.histories.evolution import _branch_spin
from pynbodyext.calculate.study.table import StudyCell
from pynbodyext.properties import (
    align_results,
    stack_results,
    match_controls,
    neighbour_environment,
    neighbour_red_fraction,
    periodic_correlation,
    conditional_percentiles,
)


def test_spin_cannot_use_masked_components():
    assert _branch_spin(StudyCell("succeeded", np.ma.array([1.0, 0.0, 0.0], mask=True))) == (None, "undefined_spin")


def test_exact_differences_above_float_precision():
    (pair,) = match_controls({"x": [2**53, 2**53 + 1, 2**53]}, [0], [1, 2], scales={"x": 1}, calipers={"x": 0})
    assert pair.control == 2


@pytest.mark.parametrize("masked", ["none", "x", "edges"])
def test_physical_edges_on_comoving_column(masked):
    sim = pynbody.new(3)
    sim.properties.update(a=0.25, h=0.5)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [1, 2, 3]
    x = sim["x"]
    edges = SimArray([0.0, 1.0, 2.0], "kpc")
    if masked == "x":
        x = np.ma.array(x, mask=False)
    if masked == "edges":
        edges = np.ma.array(edges, mask=False)
    result = conditional_percentiles(x, [1, 2, 3], edges)
    np.testing.assert_array_equal(result.population, [1, 2])


@pytest.mark.parametrize("value", [1e-200, 1e200])
def test_pair_fractions_are_invariant_to_weight_scale(value):
    points = [[0, 0, 0], [1, 0, 0]]
    kw = dict(boxsize=4, weights=[value] * 2)
    out = neighbour_red_fraction(points, [True, False], [0, 2], **kw)
    assert out.fraction[0] == pytest.approx(0.5)
    corr = periodic_correlation(points, [0, 2], **kw)
    assert corr.xi[0] == pytest.approx(6 / np.pi - 1)


def test_cross_pair_normalization_retains_finite_raw_weight():
    out = periodic_correlation(
        [[0, 0, 0]],
        [0, 1],
        boxsize=10,
        other=[[0.5, 0, 0], [0.75, 0, 0]],
        weights=[1e-308],
        other_weights=[1e308, 1e308],
    )
    assert out.total_weight == pytest.approx(2.0)
    assert out.xi[0] == pytest.approx(750 / np.pi - 1)


@pytest.mark.parametrize(
    "values,mean,error", [([1e308] * 2, 1e308, 0), ([1e200, -1e200], 0, 1e200), ([1e-210, -1e-210], 0, 1e-210)]
)
def test_jackknife_avoids_intermediate_overflow(values, mean, error):
    result = stack_results(align_results(values), errors="jackknife")
    np.testing.assert_allclose(result.mean, mean, atol=0)
    np.testing.assert_allclose(result.stderr, error, atol=0)


@pytest.mark.parametrize("distant", [1e200, 1e-200, 1e308])
def test_distant_weight_does_not_erase_an_isolated_pair(distant):
    points = [[0, 0, 0], [1, 0, 0], [4, 0, 0]]
    opts = dict(boxsize=10, weights=[1.0, 1.0, distant])
    result = neighbour_red_fraction(points, [True, False, True], [0, 2], divisions=2, **opts)
    assert result.pair_weight[0] == 2
    assert result.fraction[0] == 0.5
    assert result.jackknife[-1, 0] == 0.5
    assert periodic_correlation(points, [0, 2], **opts).pair_weight[0] == 1


def test_stack_spans_many_orders_of_magnitude():
    result = stack_results(align_results([1e-200, 2e-200, 1e200]), percentiles=[0, 25, 50])
    np.testing.assert_allclose(result.percentiles.ravel(), [1e-200, 1.5e-200, 2e-200], atol=0)


def test_stack_interpolates_without_overflowing():
    result = stack_results(align_results([-1e308, 1e308]), percentiles=[0, 25, 50, 100])
    np.testing.assert_allclose(result.percentiles.ravel(), [-1e308, -5e307, 0, 1e308], atol=0)


def test_unselected_missing_mass_cannot_change_ranks():
    masses = np.ma.array([2**53, 2**53 + 1, 100], mask=[False, False, True])
    opts = dict(boxsize=10, radius=4, targets=[0], neighbours=[0, 1])
    points = [[1, 0, 0], [2, 0, 0], [3, 0, 0]]
    result = neighbour_environment(points, masses, **opts)
    assert result.nearest_more_massive == (1,)
    masses.mask[1] = True
    with pytest.raises(ValueError, match="finite"):
        neighbour_environment(points, masses, **opts)
