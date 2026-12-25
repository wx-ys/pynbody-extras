"""A live grid keeps the recipe, units and cell measure of each measurement."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, PropertyBase
from pynbodyext.filters import Sphere
from pynbodyext.properties import ParamSum


@pytest.fixture
def grid():
    sim = pynbody.new(star=2, dm=2)
    sim["pos"] = SimArray([[1.0, 0, 0], [4.0, 0, 0]] * 2, "kpc")
    sim["mass"] = SimArray([1.0, 5.0, 2.0, 9.0], "Msol")
    return Bin1D("r", 0, 6, 2)(sim)


@pytest.mark.parametrize("entry", ["index", "apply", "selector"])
def test_validate_live_recipe_before_cached_lookup(grid, entry):
    prop = ParamSum("mass")
    selector = Sphere("2 kpc")
    query = selector if entry == "selector" else prop
    run = grid.queries.apply if entry == "apply" else grid.__getitem__
    original = run(query)
    assert run(query) is original
    if entry == "selector":
        assert len(original.sim) == 2
        selector.radius = "6 kpc"
    else:
        np.testing.assert_array_equal(original, [3, 14])
        prop.parameter = "x"
    with pytest.raises(ValueError, match="changed"):
        run(query)
    if entry == "selector":
        assert grid[Sphere("2 kpc")] is original
        assert len(grid[Sphere("6 kpc")].sim) == 4
    else:
        assert grid[ParamSum("mass")] is original
        np.testing.assert_array_equal(grid[ParamSum("x")], [2, 8])


@PropertyBase.dataclass
class WeightField(PropertyBase):
    field: str

    def calculate(self, sim, params=None):
        return sim[self.field]


def test_calculator_weight_is_checked_before_statistic_cache(grid):
    combined = Bin1D("x", 0, 6, 1)(grid.sim)
    weight = WeightField("mass")
    mass_weighted = combined.stat("x", "mean", weight=weight)
    assert combined.stat("x", "mean", weight=weight) is mass_weighted
    weight.field = "x"
    with pytest.raises(ValueError, match="changed"):
        combined.stat("x", "mean", weight=weight)
    np.testing.assert_allclose(combined.stat("x", "mean", weight=WeightField("x")), [3.4])


def test_vectorized_plain_output_keeps_integer_dtype_and_per_bin_shape(grid):
    values = grid.queries.apply(lambda s, bins: np.array([1, 2], dtype=np.int64), vectorized=True)
    assert values.dtype == np.int64
    matrix = grid.queries.apply(lambda sub: np.array([1, 2], dtype=np.int16))
    assert matrix.dtype == np.int16 and matrix.shape == (2, 2)
    with pytest.raises(TypeError, match="shape"):
        grid.queries.apply(lambda s, bins: np.zeros(4), vectorized=True)


def test_measure_override_inherits_by_selection_path(grid, monkeypatch):
    from pynbodyext.calculate import BinNDResult
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY

    registry = DEFAULT_REGISTRY.derived
    registry.keys(BinNDResult)  # Keep shipped declarations when restoring the test registry.
    monkeypatch.setitem(registry._specs, BinNDResult, registry._specs[BinNDResult].copy())

    @BinNDResult.derived("via_model_measure_probe")
    def via_model(model):
        return model["mass.sum"] / model.measure

    stars = grid.star
    inner = stars[Sphere("3 kpc")]
    sibling = grid.dm
    for view in (grid, stars, inner, sibling):
        assert view["measure"] is grid["measure"]
        view["via_model_measure_probe"]
    grid.axes.set_measure_type("r", "linear")
    for view in (grid, stars, inner, sibling, grid[Sphere("5 kpc")]):
        assert view["measure"] is grid["measure"]
        np.testing.assert_allclose(view.model.measure.in_units("kpc"), [3, 3])
        np.testing.assert_allclose(
            view["via_model_measure_probe"].in_units("Msol kpc^-1"), view["mass.density"].in_units("Msol kpc^-1")
        )
    unchanged = sibling["mass.density"]
    stars.axes.set_measure_type("r", "annulus")
    for view in (stars, inner, stars[Sphere("4.5 kpc")]):
        assert view["measure"] is stars["measure"]
        np.testing.assert_allclose(view["measure"].in_units("kpc^2"), [9 * np.pi, 27 * np.pi])
        np.testing.assert_allclose(
            view["via_model_measure_probe"].in_units("Msol kpc^-2"), view["mass.density"].in_units("Msol kpc^-2")
        )
    assert unchanged is sibling["mass.density"]
    grid.axes.set_measure_type("r", None)
    assert sibling["measure"] is grid["measure"]
    assert inner["measure"] is stars["measure"]
    np.testing.assert_allclose(inner["measure"].in_units("kpc^2"), [9 * np.pi, 27 * np.pi])
    stars.axes.set_measure_type("r", None)
    assert inner["measure"] is grid["measure"]
    np.testing.assert_allclose(inner.model.measure.in_units("kpc^3"), grid["measure"])


def test_registry_notice_invalidates_each_cached_grid_once(grid, monkeypatch):
    from pynbodyext.calculate.bins import registries
    from pynbodyext.calculate.bins.query import BinQueryService

    views = [grid, grid.star, grid.dm, grid.star[Sphere("3 kpc")]]
    visits = dict.fromkeys((view._query_service for view in views), 0)
    original = BinQueryService.invalidate_measure_dependent_cache

    def count(service):
        if service in visits:
            visits[service] += 1
        return original(service)

    monkeypatch.setattr(BinQueryService, "invalidate_measure_dependent_cache", count)
    registries._notify_measure_change("linear")
    assert list(visits.values()) == [1] * len(views)


def test_child_overrides_one_axis_and_inherits_other_changes(grid):
    plane = (Bin1D("x", 0, 6, 2) @ Bin1D("y", 0, 2, 1))(grid.sim)
    plane.star.axes.set_measure_type("x", "annulus")
    np.testing.assert_allclose(plane.star["measure"].in_units("kpc^3").ravel(), np.pi * np.array([18, 54]))
    plane.axes.set_measure_type("y", "annulus")
    np.testing.assert_allclose(plane.star["measure"].in_units("kpc^4").ravel(), np.pi**2 * np.array([36, 108]))
    np.testing.assert_allclose(plane.dm["measure"].in_units("kpc^3").ravel(), [12 * np.pi, 12 * np.pi])


def test_measure_override_prefers_exact_alias_to_another_axes_property(grid):
    plane = (Bin1D("x", 0, 2, 1, alias="u") @ Bin1D("y", 0, 1, 1, alias="x"))(grid.sim)
    assert plane.axes["x"].prop == "y"
    plane.axes.set_measure_type("x", "annulus")
    np.testing.assert_allclose(plane["measure"].in_units("kpc^3"), [[2 * np.pi]])


def test_apply_cannot_relabel_a_measurement_from_another_epoch(grid):
    grid.sim.properties.update(a=0.5, h=0.7)
    other = pynbody.new(star=2)
    other.properties.update(a=0.25, h=0.7)
    other["dist"] = SimArray([10.0, 10.0], "kpc a")
    with pytest.raises(ValueError, match="conversion context"):
        grid.queries.apply(lambda sim, indices: other["dist"], vectorized=True)
    np.testing.assert_allclose(other["dist"].in_units("kpc"), [2.5, 2.5])


def test_apply_rejects_true_overflow_during_unit_conversion(grid):
    with pytest.raises(ValueError, match="overflow"):
        grid.queries.apply(lambda s: SimArray(1e300, "kg" if s["x"][0] < 2 else "Msol"))


def test_apply_keeps_units_in_live_and_saved_columns(grid):
    from pynbodyext.calculate import ValueCodec

    column = grid.queries.apply(ParamSum("mass"), name="direct_mass")
    expected = grid["mass.sum"].in_units("kg")
    np.testing.assert_allclose(column.in_units("kg"), expected)
    codec = ValueCodec(portable_only=True)
    saved = codec.decode(codec.encode(grid))
    np.testing.assert_allclose(saved["direct_mass"].in_units("kg"), expected)


def test_mixed_apply_units_convert_before_stacking_and_promote_single_precision(grid):
    def values(sub):
        unit = "kg" if sub["x"][0] < 2 else "Msol"
        return SimArray(np.float32(1e10), unit)

    column = grid.queries.apply(values)
    np.testing.assert_allclose(column.in_units("kg"), [1e10, float(SimArray(1e10, "Msol").in_units("kg"))])


@pytest.mark.parametrize("other", [1.0, SimArray(2.0, "kpc")])
def test_apply_rejects_inconsistent_units_before_caching(grid, other):
    def values(sub):
        return SimArray(2, "Msol") if sub["x"][0] < 2 else other

    with pytest.raises(ValueError, match="units"):
        grid.queries.apply(values)
    assert grid.cache.num_cached == 0


@pytest.mark.parametrize("vectorized", [False, True])
def test_apply_separates_masked_values_and_empty_bins_with_context(grid, vectorized):
    grid.sim.properties.update(h=0.5, a=0.25)
    three = Bin1D("x", 0, 6, 3)(grid.sim)
    unit = "kpc a h^-1"

    def values(sim, index=None):
        if index is not None:
            return np.ma.array(SimArray([17, -1, 8], unit), mask=[True, False, False])
        return np.ma.array(SimArray(17 if sim["x"][0] < 2 else 8, unit), mask=sim["x"][0] < 2)

    column = three.queries.apply(values, empty=-1, vectorized=vectorized)
    np.testing.assert_allclose(column, [np.nan, -1, 8])
    np.testing.assert_allclose(column.in_units("kpc"), [np.nan, -0.5, 4])


def test_apply_masks_only_missing_components_and_allows_unitless_missing_bins(grid):
    def vector(sub):
        return np.ma.array(SimArray([2, 17], "km s^-1"), mask=[False, True])

    column = grid.queries.apply(vector)
    np.testing.assert_allclose(column.in_units("m s^-1"), [[2000, np.nan]] * 2)
    scalar = grid.queries.apply(lambda s: np.ma.masked if s["x"][0] < 2 else s["mass"].sum())
    np.testing.assert_allclose(scalar.in_units("Msol"), [np.nan, 14])
