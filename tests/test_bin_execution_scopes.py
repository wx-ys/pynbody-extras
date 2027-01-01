"""An axis defines geometry. Each calculator run on a bin borrows the outer particle frame."""

from typing import Any

import numpy as np
import pynbody
import pytest

from pynbodyext.calculate import Bin1D, BinND, CalculatorBase, Param, Pipeline, PropertyBase
from pynbodyext.filters import FamilyFilter, HighPass
from pynbodyext.properties import ParamSum
from pynbodyext.transforms import ShiftPosTo


@pytest.fixture
def sim():
    sim = pynbody.new(star=2, gas=1)
    sim["pos"].units = "kpc"
    sim.star["x"][:] = [0.25, 0.75]
    sim.gas["x"][:] = [1.25]
    return sim


def axes():
    return Bin1D("x", edges=[0, 1, 2]), Bin1D("y", edges=[-1, 1]), Bin1D("z", edges=[-1, 1])


def shift():
    return ShiftPosTo(np.array([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("bind", [lambda axis: axis.filter(FamilyFilter("star")), lambda axis: axis.transform(shift())])
@pytest.mark.parametrize(
    "build",
    [
        lambda x, y, z, f: f(x) @ y,
        lambda x, y, z, f: y @ f(x),
        lambda x, y, z, f: f(x @ y) @ z,
        lambda x, y, z, f: z @ f(x @ y),
        lambda x, y, z, f: BinND((f(x), y)),
        lambda x, y, z, f: BinND((y, f(x))),
        lambda x, y, z, f: BinND((f(x),)),
    ],
)
def test_ambiguous_axis_scope_is_rejected(build, bind):
    with pytest.raises(ValueError, match="complete grid"):
        build(*axes(), bind)


def test_explicit_product_requires_individual_axes():
    x, y, z = axes()
    with pytest.raises(TypeError, match="Bin1D"):
        BinND((x @ y, z))


def test_scoped_single_and_complete_grids_replay_and_subselect(sim):
    x, y, z = axes()
    for plan in (x, x @ y, x @ y @ z):
        scoped = plan.filter(FamilyFilter("star"))
        grid = scoped(sim)
        np.testing.assert_array_equal(grid["count"].ravel(), [2, 0])
        np.testing.assert_array_equal(grid[HighPass("x", 0.5)]["count"].ravel(), [1, 0])
        replay = CalculatorBase.from_key(scoped.select("count").signature_key)
        np.testing.assert_array_equal(replay(sim)["count"].ravel(), [2, 0])


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("eager", [False, True])
def test_bin_transform_cannot_change_later_bins_or_snapshot(sim, managed, eager):
    before = sim["pos"].copy()
    calc = ParamSum("x").transform(shift())
    x = axes()[0]
    job = x.with_active([calc]) if eager else x
    grid = Pipeline({"g": job})(sim)["g"] if managed else job(sim)
    np.testing.assert_allclose(grid[calc], [-1, 0.25])
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


def test_standalone_query_restores_outer_frame_even_after_failure(sim):
    @PropertyBase.dataclass
    class Broken(PropertyBase):
        def calculate(self, sim, params=None):
            raise ValueError("no measurement")

    x = axes()[0]
    outer = x.transform(shift(), revert=False)(sim)
    existing = sim.current_transformation()
    try:
        assert existing is not None
        before = sim["pos"].copy()
        with pytest.raises(ValueError, match="no measurement"):
            outer.queries.apply(Broken().transform(shift()))
        np.testing.assert_array_equal(sim["pos"], before)
        assert sim.current_transformation() is existing
    finally:
        existing.revert()


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        lambda: ParamSum("x").transform(shift(), revert=False),
        lambda: ParamSum("x").transform(shift().revert(False)),
        lambda: ParamSum("x").transform(shift().then(shift().revert(False))),
        lambda: ParamSum("x").filter(HighPass("x", 0.0).transform(shift(), revert=False)),
    ],
)
def test_irreversible_policy_rejected_before_first_bin(sim, managed, query):
    before = sim["pos"].copy()
    calc = query()
    x = axes()[0]
    with pytest.raises(ValueError, match="reversible"):
        if managed:
            Pipeline({"g": x.with_active([calc])})(sim)
        else:
            x(sim)[calc]
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


@pytest.mark.usefixtures("extension_registry")
def test_unrestricted_callback_cannot_mix_frame_and_assignment(sim):
    @Bin1D.derived("custom_x_sum")
    def custom_x_sum(model):
        return np.bincount(model.particle_bin, weights=model.sim["x"], minlength=model.nbins)

    plan = Bin1D("x", edges=[-1, 0, 1]).with_active(["x.sum"]).transform(shift())
    grid = Pipeline({"g": plan})(sim)["g"]
    np.testing.assert_allclose(grid["x.sum"], [-1.0, 0.25])
    np.testing.assert_array_equal(grid["count"], [2, 1])
    with pytest.raises(ValueError, match="frame"):
        grid["custom_x_sum"]


def test_lazy_calculator_selector_borrows_grid_frame(sim):
    before = sim["pos"].copy()
    grid = axes()[0](sim)
    selector = HighPass("x", 0.0).transform(shift())
    np.testing.assert_array_equal(grid[selector]["count"], [0, 1])
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


def test_scoped_coordinate_and_weight_are_values_not_grid_scopes(sim):
    @PropertyBase.dataclass
    class AxisX(PropertyBase):
        def calculate(self, sim, params=None):
            return sim["x"]

    before = sim["pos"].copy()
    source = AxisX().transform(shift())
    x = Bin1D(source, edges=[-1, 0, 1])
    grid = (x @ axes()[1])(sim)
    np.testing.assert_array_equal(grid["count"].ravel(), [2, 1])
    np.testing.assert_array_equal(grid.star["count"].ravel(), [2, 0])
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None
    weight = AxisX().transform(ShiftPosTo(np.array([-1.0, 0.0, 0.0])))
    weighted = axes()[0](sim).stat("x", "mean", weight=weight)
    np.testing.assert_allclose(weighted, [(0.25 * 1.25 + 0.75 * 1.75) / 3, 1.25])
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


def test_only_isolated_queries_and_dynamic_axes_get_new_frame_identity(sim):
    x = axes()[0]
    raw = ParamSum("x")
    moved = raw.transform(ShiftPosTo(np.array([0.25, 0.0, 0.0])))
    assert "bin_query_version" not in x.to_signature().payload
    assert x.with_active(["count"]).to_signature().payload["bin_query_version"] == 1
    assert x.with_active([raw]).to_signature().payload["bin_query_version"] == 2
    assert x.with_active(["x.mean", moved]).to_signature().payload["bin_query_version"] == 3
    assert "bin_query_version" not in Bin1D("x", 0, raw, 1).to_signature().payload
    dynamic = Bin1D("x", 0, moved, 1)
    assert dynamic.to_signature().payload["bin_query_version"] == 3
    before = sim["pos"].copy()
    grid = CalculatorBase.from_key(dynamic.signature_key)(sim)
    np.testing.assert_allclose(grid.edges, [0.0, 1.5])
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


def test_forbid_persistent_axis_changes_before_entering_scope(sim):
    before = sim["pos"].copy()
    bound = ParamSum("x").transform(shift(), revert=False)
    with pytest.raises(ValueError, match="reversible"):
        Bin1D("x", 0, bound, 2)(sim)
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None


@pytest.mark.parametrize("managed", [True, False])
def test_direct_transform_dependency_expires_before_next_coordinate(sim, managed):
    @PropertyBase.dataclass
    class MovedX(PropertyBase):
        move: Param[Any]

        def calculate(self, sim, params=None):
            return sim["x"]

    before = sim["pos"].copy()
    moved = Bin1D(MovedX(shift()), edges=[-1, 0, 1])
    plan = moved @ axes()[0]
    grid = Pipeline({"grid": plan})(sim)["grid"] if managed else plan(sim)
    np.testing.assert_array_equal(sim["pos"], before)
    assert sim.current_transformation() is None
    np.testing.assert_array_equal(grid["count"], [[2, 0], [0, 1]])
