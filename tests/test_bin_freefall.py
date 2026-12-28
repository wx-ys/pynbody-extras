"""Physical midpoint gravity and mass-paired cooling as scalar radial fields."""

from typing import get_type_hints

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec
from pynbodyext.properties import FreeFallProfile


@pytest.fixture
def halo():
    s = pynbody.new(gas=4, dm=2)
    s.properties.update(a=0.5, h=0.25)
    s["pos"].units, s["mass"].units = "kpc a h^-1", "Msol h^-1"
    s["x"][:] = [1, 2, 3, 4, 0, 1]
    s["mass"][:] = [3, 1, 2, 5, 10, 2]
    s.gas["tcool"] = SimArray([2000, 500, 1000, 3000], "Myr")
    s.gas["u"] = SimArray([4, 1, 3, 1], "km^2 s^-2")
    s.gas["loss"] = SimArray([2, 2, -1, 0], "km^2 s^-2 Gyr^-1")
    return s


def rings():
    return Bin1D("r", edges=[0, 2, 4], include_rightmost=False)


@pytest.mark.parametrize("boundary, expected", [("strict", [40, 64]), ("inclusive", [60, 72])])
@pytest.mark.parametrize("definition, coefficient", [("local", 2.0), ("mean_density", np.pi**2 / 8)])
def test_midpoints_include_the_interior_and_resolve_ties(halo, boundary, expected, definition, coefficient):
    plan = rings()
    q = plan.queries.free_fall(boundary=boundary, definition=definition)
    grid = plan(halo)
    radius = np.array([2, 6])
    np.testing.assert_allclose(grid[q.radius].in_units("kpc"), radius)
    np.testing.assert_allclose(grid[q.enclosed_mass].in_units("Msol"), expected)
    gravity = units.G.in_units("kpc^3 Msol^-1 Gyr^-2")
    fall = np.sqrt(coefficient * radius**3 / (gravity * np.array(expected)))
    np.testing.assert_allclose(grid[q.free_fall_time].in_units("Gyr"), fall)
    job = plan[q.free_fall_time]
    np.testing.assert_allclose(CalculatorBase.from_key(job.signature_key)(halo), fall)
    if boundary == "strict" and definition == "mean_density":
        np.testing.assert_allclose(grid["free_fall_time"], fall)
        assert not np.array_equal(grid["enclosed_mass"], grid[q.enclosed_mass])


@pytest.mark.parametrize("source", [{"cooling_time_field": "tcool"}, {"cooling_rate_field": "loss"}])
def test_cooling_uses_gas_and_free_fall_uses_all_gravitating_families(halo, source):
    plan = Bin1D("r", edges=[0, 3, 4], include_rightmost=False)
    q = plan.queries.free_fall(**source)
    names = (
        "cooling_mass_fraction",
        "cooling_time",
        "cooling_to_free_fall",
        "paired_mass",
        "mean_cooling_to_free_fall",
        "ratio_of_means",
    )
    ref = FreeFallProfile([0, 3, 4], **source)(halo)
    selected = plan.select(*(getattr(q, name) for name in names))
    codec = ValueCodec(portable_only=True)
    grid = codec.decode(codec.encode(CalculatorBase.from_key(selected.signature_key)(halo)))
    for name in names:
        np.testing.assert_allclose(grid[getattr(q, name)], ref[name])
    assert grid[q.mean_cooling_to_free_fall][0] != pytest.approx(grid[q.ratio_of_means][0])
    np.testing.assert_allclose(grid[q.paired_mass].in_units("Msol"), [16, 8 if "cooling_time_field" in source else 0])
    with pytest.raises(KeyError):
        _ = grid[q.free_fall_time]


def test_missing_config_and_invalid_shells_do_not_change_the_boundary(halo):
    q = rings().queries.free_fall()
    for bad in (
        Bin1D("r", edges=[0, 2, 4]),
        Bin1D("rxy", edges=[0, 2, 4], include_rightmost=False),
        Bin1D("r", lows=[0, 2.5], highs=[2, 4], include_rightmost=False),
    ):
        grid = bad(halo)
        assert "free_fall_time" not in grid.queries.names()
        with pytest.raises((KeyError, ValueError)):
            _ = grid[q.free_fall_time]
    with pytest.raises(ValueError):
        _ = rings()(halo)[q.cooling_time]
    with pytest.raises(ValueError):
        rings().queries.free_fall(cooling_time_field="tcool", cooling_rate_field="loss")
    with pytest.raises(ValueError):
        rings().queries.free_fall(definition="other")


def test_gravitating_mass_below_first_edge_and_exactly_at_midpoint(halo):
    plan = Bin1D("r", edges=[1.5, 2.5], include_rightmost=False)
    halo["x"][0] = np.nextafter(2.0, np.inf)
    grid = plan(halo)
    strict = plan.queries.free_fall()
    inclusive = plan.queries.free_fall(boundary="inclusive")
    np.testing.assert_allclose(grid[strict.enclosed_mass], [48])
    np.testing.assert_allclose(grid[inclusive.enclosed_mass], [52])


def test_scaled_identical_units_preserve_exact_free_fall_midpoint():
    sim = pynbody.new(dm=3)
    sim["pos"].units, sim["mass"].units = "49 kpc", "Msol"
    sim["x"][:] = [0.5, 1.0, 1.5]
    sim["mass"][:] = [1.0, 3.0, 5.0]
    plan = Bin1D("r", edges=[0, 2], include_rightmost=False)
    grid = plan(sim)
    for boundary, expected in (("strict", 1), ("inclusive", 4)):
        query = plan.queries.free_fall(boundary=boundary)
        np.testing.assert_array_equal(grid[query.radius], [49.0])
        np.testing.assert_array_equal(grid[query.enclosed_mass], [expected])


def test_actual_gadget_gravity_from_unbinned_inner_matter(subfind):
    halo = subfind.halos()[0]
    radii = np.linalg.norm(np.asarray(halo["pos"], dtype=float), axis=1)
    context = halo.conversion_context()
    mass = np.asarray(halo["mass"], dtype=float) * halo["mass"].units.ratio("Msol", **context)
    scale = halo["pos"].units.ratio("kpc", **context)
    edges = np.quantile(radii, [0.1, 0.25, 0.7, 0.9])
    midpoints = (edges[:-1] + edges[1:]) / 2
    enclosed = np.array([mass[radii < r].sum() for r in midpoints])
    expected = np.sqrt(2 * (midpoints * scale) ** 3 / (units.G.in_units("kpc^3 Msol^-1 Gyr^-2") * enclosed))
    plan = Bin1D("r", edges=edges, include_rightmost=False)
    q = plan.queries.free_fall(definition="local")
    assert set(get_type_hints(type(q))) == set(vars(q))
    grid = plan.select(q.radius, q.enclosed_mass, q.free_fall_time)(halo)
    np.testing.assert_allclose(grid[q.radius].in_units("kpc"), midpoints * scale)
    np.testing.assert_allclose(grid[q.enclosed_mass].in_units("Msol"), enclosed, rtol=2e-12)
    np.testing.assert_allclose(grid[q.free_fall_time].in_units("Gyr"), expected, rtol=2e-12)
