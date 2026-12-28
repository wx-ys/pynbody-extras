"""Only the evolving ellipsoids assign members for a geometry-only recipe."""

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, BinND, CalculatorBase
from pynbodyext.calculate.bins.executor import BinExecutor
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import EllipsoidProfile, ParamSum


@pytest.fixture
def sim():
    sim = pynbody.new(star=3, gas=1)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["mass"][:] = 1
    sim.star["pos"][:] = np.eye(3)
    sim.gas["x"][:] = 10
    return sim


@pytest.mark.parametrize("product", [False, True])
@pytest.mark.parametrize("kind", ["explicit", "gaps", "generated", "dynamic"])
def test_spherical_plan_avoids_assigning_unused_members(sim, monkeypatch, product, kind):
    options = {
        "explicit": {"edges": [0, 1.5, 3]},
        "gaps": {"lows": [0, 2], "highs": [1.5, 3]},
        "generated": {"vmin": 0, "vmax": "3000 pc", "nbins": 2},
        "dynamic": {"vmin": 0, "vmax": ParamSum("r"), "nbins": 2},
    }
    axis = Bin1D("r", **options[kind])
    plan = BinND((axis,)) if product else axis
    fit = EllipsoidProfile(plan, min_particles=3).filter(FamilyFilter("star"))
    replay = CalculatorBase.from_key(fit.signature_key)

    def unexpected_membership(*args, **kwargs):
        pytest.fail("The spherical particle assignment is unused in this iterative fit.")

    monkeypatch.setattr(BinExecutor, "assign_particles", unexpected_membership)
    result = replay(sim)
    np.testing.assert_allclose(result["r_max"].in_units("pc"), [1500, 3000])
    np.testing.assert_array_equal(result["count"], [3, 0])
    np.testing.assert_array_equal(result["converged"], [True, False])


def test_shape_preserves_requests_and_named_dependencies(sim):
    axis = Bin1D("r", edges=[0, 2])
    with pytest.raises(KeyError, match="unknown_mass"):
        EllipsoidProfile(axis.with_active(["unknown_mass.sum"]))(sim)
    named = EllipsoidProfile(axis.keep("grid")).run(sim)
    assert "grid" in named.named
    bound = EllipsoidProfile(Bin1D("r", 0, ParamSum("r").keep("outer"), 2)).run(sim)
    np.testing.assert_allclose(bound.named["outer"].record.value, 13.0)


def test_shape_dynamic_limit_retains_its_observed_selection_path(sim):
    outer = ParamSum("r").filter(FamilyFilter("star"))
    axis = Bin1D("r", 0, outer, 2)
    direct = EllipsoidProfile(axis).run(sim)
    recorded = EllipsoidProfile(axis.keep("grid")).run(sim)
    np.testing.assert_array_equal(direct.value["r_max"], [1.5, 3.0])
    assert direct.selection_observations.uses == recorded.selection_observations.uses
    (use,) = direct.selection_observations.uses
    assert use.occurrence_path == ("init", "bins", "init", "vmax", "scope", "filter")


def test_shape_validates_live_view_and_axis_contract(sim):
    axis = Bin1D("r", edges=[0, 2])
    live = axis(sim)
    np.testing.assert_array_equal(EllipsoidProfile(live)(sim)["count"], [3])
    for other in (live, axis.filter(FamilyFilter("star"))):
        with pytest.raises(ValueError, match="same particle view"):
            EllipsoidProfile(other)(sim.star)
    for plan in (axis @ Bin1D("x", edges=[0, 2]), Bin1D("rxy", edges=[0, 2]), Bin1D("r", edges=[-1, 2])):
        with pytest.raises(ValueError, match="bins"):
            EllipsoidProfile(plan)(sim)
