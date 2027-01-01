"""Membership controls independent of NumPy's mixed comparison promotion."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinAxis, CalculatorBase, FilterBase
from pynbodyext.properties import ParamSum


def sample(masses):
    sim = pynbody.new(star=len(masses))
    sim["mass"] = SimArray(masses, "Msol")
    return sim


@pytest.mark.parametrize("kind", [np.uint64, np.int64])
@pytest.mark.parametrize(
    "closed, gap, expected", [(True, False, [6, 56]), (False, False, [6, 24]), (True, True, [6, 96])]
)
def test_exact_membership_and_mass_at_float_edges(kind, closed, gap, expected):
    a = 2**53
    sim = sample([1, 2, 4, 8, 16, 32, 64])
    sim["tag"] = np.arange(a - 1, a + 6, dtype=kind)
    bounds = (
        {"lows": [float(a), float(a + 4)], "highs": [float(a + 2), float(a + 6)]}
        if gap
        else {"edges": [float(a), float(a + 2), float(a + 4)]}
    )
    plan = Bin1D("tag", include_rightmost=closed, **bounds)
    for recipe in (plan, CalculatorBase.from_key(plan.signature_key)):
        grid = recipe(sim)
        np.testing.assert_array_equal(grid["mass.sum"], expected)
        np.testing.assert_array_equal(grid.valid_mask, [False, True, True, not gap, not gap, closed, gap])


def test_large_integer_edges_do_not_move_onto_float_coordinates():
    a = 2**53
    bounds = np.array([a + 1, a + 3, a + 5], dtype=np.uint64)
    axis = BinAxis("id", "id", bounds[:-1], bounds[1:])
    labels, valid = axis.assign(np.array([a, a + 2, a + 4, a + 6], float))
    np.testing.assert_array_equal(labels, [-1, 0, 1, -1])
    np.testing.assert_array_equal(valid, [False, True, True, False])


@pytest.mark.parametrize("mode", ["equaln", "quantile"])
@pytest.mark.parametrize("endpoint, closed", [(1.1, True), (1.0, False)])
def test_generated_edges_sample_only_possible_members(mode, endpoint, closed):
    sim = sample([1, 2, 4, 8])
    sim["q"] = np.array([0, 0.25, 0.5, endpoint], np.float32)
    grid = Bin1D("q", 0.0, endpoint, 2, mode=mode, include_rightmost=closed)(sim)
    np.testing.assert_array_equal(grid.edges, [0.0, 0.25, endpoint])
    np.testing.assert_array_equal(grid["mass.sum"], [1, 6])


@pytest.mark.parametrize("hidden", [0.6, 1.8, 500.0])
def test_missing_coordinate_is_excluded_from_range_membership_and_mass(hidden):
    sim = sample([1, 3, 5])

    def coord(sim):
        return np.ma.array(SimArray([0.2, hidden, 1.6], "kpc"), mask=[False, True, False])

    explicit = Bin1D(coord, edges=[0, 1, 2])(sim)
    inferred = Bin1D(coord, nbins=2, mode="equaln")(sim)
    np.testing.assert_allclose(inferred.edges.in_units("pc"), [200, 900, 1600])
    for result in (explicit, inferred):
        np.testing.assert_array_equal(result.valid_mask, [True, False, True])
        np.testing.assert_array_equal(result["count"], [1, 1])
        np.testing.assert_array_equal(result["mass.sum"], [1, 5])


@FilterBase.dataclass
class Membership(FilterBase):
    hidden: bool
    missing: bool

    def calculate(self, sim, params=None):
        return np.ma.array([True, self.hidden, False], mask=[False, self.missing, False])


@pytest.mark.parametrize("hidden", [False, True])
def test_unknown_membership_cannot_filter_particles(hidden):
    sim = sample([1, 3, 5])
    selected = Membership(hidden, True)
    with pytest.raises(ValueError, match="mask"):
        selected(sim)
    with pytest.raises(ValueError, match="mask"):
        ParamSum("mass").filter(selected)(sim)
    assert ParamSum("mass").filter(Membership(hidden, False))(sim) == (4 if hidden else 1)


@pytest.mark.parametrize("hidden", [False, True])
def test_particle_and_bin_membership_need_known_selectors(hidden):
    sim = sample([1, 3, 5])
    sim["x"][:] = [0.5, 0.8, 1.5]
    grid = Bin1D("x", edges=[0.0, 1.0, 2.0])(sim)
    with pytest.raises(ValueError, match="mask"):
        grid.particles_at_bin[np.ma.array([True, hidden], mask=[False, True])]
    with pytest.raises(ValueError, match="mask"):
        grid[np.ma.array([True, hidden, False], mask=[False, True, False])]
    np.testing.assert_array_equal(grid.particles_at_bin[np.ma.array([True, False], mask=False)]["mass"], [1, 3])
