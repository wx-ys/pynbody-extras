"""Boundary ownership and measurement identity on live and saved grids."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, BinAxis, BinsArray, PropertyBase
from pynbodyext.calculate.bins import registries
from pynbodyext.calculate.bins._adapters.profiles import _detach as detach_profile_value
from pynbodyext.calculate.bins.archive import detach_field
from pynbodyext.calculate.bins.builtins.reductions import Maximum, Minimum
from pynbodyext.calculate.bins.extensions import BinQuery
from pynbodyext.calculate.bins.profiles import AsProfile, GridProfilePlan, GridProfiles


@pytest.fixture
def cloud():
    sim = pynbody.new(gas=4)
    sim["pos"] = SimArray([[0.5, 0.5, 0], [0.5, 1.5, 0], [1.5, 0.5, 0], [1.5, 1.5, 0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol")
    sim["smooth"] = SimArray(np.ones(4), "kpc")
    return sim


def _xy(cloud, size=2):
    return (Bin1D("x", 0, size, 2) @ Bin1D("y", 0, 2, 2))(cloud)


def test_array_weight_cache_distinguishes_unit_scales(cloud):
    grid = _xy(cloud)
    for scale in (1.1234, 1.1235):
        weight = SimArray(np.ones(4), f"{scale} kpc")
        result = grid.stat("mass", "sum", weight=weight)
        assert float(result.in_units("Msol kpc")[0, 0]) == pytest.approx(scale)


@pytest.mark.parametrize(
    "reorder", [lambda a: a.T.copy(), lambda a: a[[1, 0]], lambda a: a.T + 1, lambda a: a.take([1, 0], axis=0)]
)
def test_rearranged_square_fields_cannot_revive_grid(cloud, reorder):
    field = _xy(cloud)["mass.sum"]
    moved = reorder(field)
    assert not isinstance(moved, BinsArray) or (not moved.shape_bins and moved.name is None)


def test_arithmetic_requires_matching_cell_boundaries_to_claim_alignment(cloud):
    a = _xy(cloud)["mass.sum"]
    b = _xy(cloud, 4)["mass.sum"]
    assert (a + _xy(cloud)["mass.sum"]).shape_bins == (2, 2)
    result = a + b
    assert not isinstance(result, BinsArray) or not result.shape_bins


@pytest.mark.parametrize("mixed_inputs", [True, False])
def test_mixed_grid_arithmetic_cannot_overwrite_typed_output(cloud, mixed_inputs):
    a = _xy(cloud)["mass.sum"].copy()
    b = _xy(cloud, 4)["mass.sum"].copy()
    output = a if mixed_inputs else b
    before = np.array(output)
    with pytest.raises(ValueError, match="grid"):
        np.add(a, b if mixed_inputs else a, out=output)
    np.testing.assert_array_equal(output, before)
    np.add(a, a, out=a)
    np.testing.assert_array_equal(a, [[2, 4], [6, 8]])


@pytest.mark.parametrize(
    "write",
    [
        lambda a, b: np.add.at(a, [0, 1], b),
        lambda a, b: np.copyto(a, b),
        lambda a, b: a.__setitem__(slice(None), b),
        lambda a, b: np.take(b, [1, 0], 0, a),
        lambda a, b: np.take(b, [1, 0], axis=0, out=a),
        lambda a, b: b.take([1, 0], axis=0, out=a),
    ],
)
def test_mixed_grid_inplace_writes_fail_before_mutation(cloud, write):
    a = _xy(cloud)["mass.sum"].copy()
    b = _xy(cloud, 4)["mass.sum"].copy()
    before = np.array(a)
    with pytest.raises(ValueError, match="grid"):
        write(a, b)
    np.testing.assert_array_equal(a, before)
    assert a.shape_bins == (2, 2)
    write(a, np.asarray(b))
    assert not np.array_equal(a, before)


@pytest.mark.parametrize("x", [Bin1D("x", edges=[0.0, 1e-9, 5e-9]), Bin1D("x", lows=[0.0, 2.0], highs=[1.0, 3.0])])
def test_sph_requires_uniform_connected_cells(cloud, x):
    grid = (x @ Bin1D("y", 0, 2, 1))(cloud)
    with pytest.raises(ValueError, match="evenly spaced"):
        grid.sph_render["mass.sum"]


@pytest.mark.parametrize("detach", [detach_field, detach_profile_value])
def test_detached_measurements_own_read_only_values_without_a_snapshot(cloud, detach):
    field = _xy(cloud)["mass.sum"]
    detached = detach(field)
    assert detached.units == field.units
    assert detached.sim is None
    assert not detached.flags.writeable
    assert not np.shares_memory(np.asarray(detached), np.asarray(field))
    np.testing.assert_array_equal(detached, field)


def test_saved_density_alias_checks_typed_version(cloud):
    saved = _xy(cloud).select("mass.sum.density")
    assert saved["density"] is saved["mass.sum.density"]
    for key in ("density", "mass.density"):
        with pytest.raises(KeyError):
            saved[BinQuery(key, 999)]


def test_log_axis_owns_requested_last_endpoint(cloud):
    cloud["x"][:] = [1, 8, np.nextafter(1.0, 0.0), np.nextafter(8.0, np.inf)]
    grid = Bin1D("x", 1, 8, 2, mode="log")(cloud)
    np.testing.assert_array_equal(grid["count"], [1, 1])


def test_fully_specified_axis_needs_no_finite_input(cloud):
    cloud["x"][:] = np.nan
    grid = Bin1D("x", 0, 2, np.int64(2))(cloud)
    np.testing.assert_array_equal(grid["count"], [0, 0])


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({}, "nbins is required"),
        ({"vmin": 0, "vmax": 2}, "nbins is required"),
        ({"lows": [0]}, "lows and highs"),
        ({"highs": [2]}, "lows and highs"),
        ({"edges": [0, 2], "nbins": 1}, "edges cannot be mixed with vmin/vmax/nbins"),
        ({"edges": [0, 2], "lows": [0], "highs": [2]}, "edges cannot be mixed with lows/highs"),
        ({"lows": [0], "highs": [2], "vmin": 0}, "lows/highs cannot be mixed"),
        ({"nbins": 2, "out_of_range": "raise"}, "out_of_range"),
    ],
)
def test_invalid_axis_declaration_fails_at_construction(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Bin1D("r", **kwargs)


@pytest.mark.parametrize("count", [True, 1.9, 0, np.int32(-1)])
def test_bin_count_is_checked_as_soon_as_known(cloud, count):
    with pytest.raises(ValueError, match="nbins"):
        Bin1D("x", nbins=count)
    plan = Bin1D("x", nbins=lambda sim: count)
    with pytest.raises(ValueError, match="nbins"):
        plan(cloud)


def test_axis_resolution_stays_lazy(cloud):
    calls = []

    @PropertyBase.dataclass
    class Count(PropertyBase):
        def calculate(self, sim, params=None):
            calls.append("count")
            return np.int64(2)

    def edges(sim):
        calls.append("edges")
        return [0, 1, 2]

    generated = Bin1D("x", nbins=Count())
    fixed = Bin1D("x", edges=edges)
    paired = Bin1D("x", lows=lambda sim: [0, 1], highs=lambda sim: [1, 2])
    assert not calls
    for plan in (generated, fixed, paired):
        np.testing.assert_array_equal(plan(cloud)["count"], [2, 2])
    assert calls == ["count", "edges"]

    incompatible = Bin1D("x", 0, 2, nbins=2, units="pc")
    with pytest.raises(ValueError, match="current units"):
        incompatible(cloud)


def test_axis_normalizes_list_bounds():
    axis = BinAxis("x", "x", [0, 1], [1, 2])
    np.testing.assert_array_equal(axis.centers, [0.5, 1.5])


@pytest.mark.parametrize("kind,key", [(Minimum, "min"), (Maximum, "max")])
def test_direct_extrema_reject_weights(kind, key):
    with pytest.raises(ValueError, match="does not accept a weight"):
        kind(key)(np.array([1.0, 2.0]), np.array([0.0, 1.0]))


def test_skewness_with_small_positive_variance(cloud):
    cloud["mass"][:] = [1.0, 0.0, 1e-250, 0.0]
    grid = Bin1D("x", 0, 2, 1)(cloud)
    np.testing.assert_allclose(grid["x.skewness@mass"], [1e125])


def test_property_change_invalidates_dependent_density(cloud, monkeypatch):
    monkeypatch.setitem(registries.AXIS_PROPERTIES, "scale_probe", lambda a: a.widths)
    monkeypatch.setitem(registries.AXIS_MEASURES, "x", lambda a: a.scale_probe)
    grid = Bin1D("x", 0, 2, 2)(cloud)
    np.testing.assert_allclose(grid["density"], [3, 7])
    BinAxis.register_property("scale_probe", lambda a: 2 * a.widths, overwrite=True)
    np.testing.assert_allclose(grid["density"], [1.5, 3.5])


def test_particle_selection_accepts_boolean_lists(cloud):
    grid = _xy(cloud)
    child = grid[[True, False, False, True]]
    np.testing.assert_array_equal(child["count"], np.eye(2))
    with pytest.raises(TypeError):
        grid[[True, 0, 0, 1]]


def test_grouped_statistic_diagnostics_match_individual_access(cloud):
    grid = _xy(cloud)
    grid.query("mass.sum", "mass.mean")
    assert [e["key"] for e in grid.cache.queries() if e["event"] == "query"] == ["mass.sum", "mass.mean"]


def test_profile_selection_type_hints_resolve():
    for host in (GridProfiles, GridProfilePlan, AsProfile):
        assert "keys" in get_type_hints(host.select)


def test_missing_gas_and_failed_family_lookup_are_distinct(cloud, monkeypatch):
    grid = _xy(cloud)

    def fail():
        raise OSError("unavailable family metadata")

    monkeypatch.setattr(grid, "families", fail)
    with pytest.raises(OSError, match="family metadata"):
        grid["gas_fraction"]


def test_circular_speed_at_point_mass_with_pc_radius_and_kpc_positions():
    require_native()
    sim = pynbody.new(dm=1)
    sim["pos"] = SimArray([[0.0, 0.0, 0.0]], "kpc")
    sim["mass"] = SimArray([1e10], "Msol")
    sim["smooth"] = SimArray([0.0], "kpc")
    sim["rxy"].convert_units("pc")
    speed = Bin1D("rxy", "1 kpc", "3 kpc", 2)(sim)["vcirc"]
    expected = np.sqrt(units.G.in_units("kpc Msol**-1 km**2 s**-2") * 1e10 / np.array([1.5, 2.5]))
    np.testing.assert_allclose(speed.in_units("km s^-1"), expected, rtol=1e-6)
