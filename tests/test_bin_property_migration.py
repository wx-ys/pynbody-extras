"""The same physical fields and post operations from recipes, results and archives."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, ValueCodec
from pynbodyext.properties import (
    ConditionalDistribution,
    JeansAnalysis,
    LensingProfile,
    PPVCube,
    SpectroscopicTemperature,
    StarFormationLaw,
    position_velocity,
    ppv_spectrum,
)


def replay(node):
    restored = CalculatorBase.from_key(node.signature_key)
    assert restored.signature_key == node.signature_key
    return restored


def portable(value):
    codec = ValueCodec(portable_only=True)
    return codec.decode(codec.encode(value))


@pytest.fixture
def galaxy():
    sim = pynbody.new(star=4, gas=4)
    sim.properties.update(a=0.5, h=0.25, time=units.Unit("1 Gyr"))
    sim["pos"].units = "kpc a h^-1"
    sim["vel"].units = "km s^-1"
    sim["mass"] = SimArray(np.arange(1.0, 9.0), "Msol h^-1")
    for pop in (sim.star, sim.gas):
        pop["x"][:] = [0.1, 0.5, 1.0, 1.2]
        pop["vz"][:] = [0.0, -2.0, 2.0, 3.0]
    sim.star["massform"] = SimArray([1e8, 1e8, 2e8, 4e8], "Msol")
    sim.star["tform"] = SimArray([100, 900, 1000, -1], "Myr")
    sim.gas["instant"] = SimArray([0.0, 1.0, 2.0, 3.0], "Msol yr^-1")
    sim.gas["cs"] = SimArray([2.0, 3.0, 4.0, 5.0], "km s^-1")
    sim.gas["rho"] = SimArray([2.0, 3.0, 4.0, 5.0], "Msol kpc^-3")
    sim.gas["temp"] = SimArray([1e5, 1e6, 2e6, 3e6], "K")
    for field in ("ne", "nH"):
        sim.gas[field] = SimArray([1.0, 2.0, 3.0, 4.0], "cm^-3")
    return sim


def xy():
    return Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[-1, 1, 2, 3])


def compare(actual, expected):
    if units.has_unit(expected):
        assert units.has_unit(actual)
        actual = actual.in_units(expected.units)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, equal_nan=True)


def test_select_is_one_detached_versioned_grid(galaxy):
    axis = Bin1D("rxy", edges=[0, 1, 2])
    f = axis.queries.fourier(m=4, min_particles=2).amplitude
    job = axis.with_active(["mass.sum"]).select("count", f)
    for data in (axis(galaxy).select("count", f), replay(job)(galaxy)):
        assert not hasattr(data, "sim") and len(data.keys()) == 2
        assert not data["count"].flags.writeable
        assert data[f].bins is data["count"].bins
        compare(portable(data)[f], axis(galaxy)[f])
        with pytest.raises(KeyError):
            data["mass.sum"]
    with pytest.raises(ValueError):
        axis.select()


def test_conditional_on_detached_grid_with_empty_cells(galaxy):
    plan = xy()
    args = dict(axis="x", numerator="mass.sum", threshold="2 kpc")
    ref = ConditionalDistribution(source=plan, **args)(galaxy)
    direct = plan(galaxy).conditional(**args)
    saved = portable(plan.select("count", "mass.sum")(galaxy))
    for result in (direct, replay(plan.conditional(**args))(galaxy), saved.conditional(**args)):
        for key in ("total", "edges", "density", "above_fraction", "forward_mean"):
            compare(result[key], ref[key])
        compare(result["edges"].in_units("kpc"), [0, 2, 4])
        compare(result["total"].in_units("Msol"), [144, 0, 0])
    with pytest.raises(KeyError, match="count"):
        plan.select("mass.sum")(galaxy).conditional("x")
    with pytest.raises(ValueError, match="additive"):
        plan.conditional("x", field="mass.mean")(galaxy)


def test_lensing_physical_inner_mass_and_distinct_frequency(galaxy):
    rings = Bin1D("rxy", edges=[0.25, 1.0, 2.0, 3.0])
    lens = rings.queries.lensing("50 Msol kpc^-2", background=0.2)
    ref = LensingProfile(rings, 50.0, background=0.2)(galaxy)
    grid = rings(galaxy)
    for field in ("sigma", "mean_sigma", "delta_sigma", "kappa", "tangential_shear", "annular_mass", "enclosed_mass"):
        key = getattr(lens, field)
        compare(grid[key], ref[field])
        compare(replay(rings[key])(galaxy), ref[field])
    assert grid[lens.enclosed_mass][0] > grid[lens.annular_mass][0]
    compare(grid["delta_sigma"], ref["delta_sigma"])
    assert grid["kappa"].units != grid[lens.kappa].units
    front = rings.queries.lensing(np.inf)
    compare(replay(rings[front.tangential_shear])(galaxy), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="contiguous"):
        Bin1D("rxy", lows=[0, 1.5], highs=[1, 2])(galaxy)[lens.sigma]


@pytest.mark.parametrize("plan", [Bin1D("rxy", edges=[0, 1.0, 2.0, 3.0]), xy()])
def test_law_uses_formed_mass_and_physical_area(galaxy, plan):
    fields = plan.queries.star_formation(window="100 Myr", gas_sfr_field="instant")
    ref = StarFormationLaw(plan, gas_sfr_field="instant")(galaxy)
    grid = plan(galaxy)
    for name in (
        "gas_mass",
        "gas_surface_density",
        "sfr",
        "sfr_surface_density",
        "depletion_time",
        "gas_sfr",
        "gas_sfr_surface_density",
        "gas_depletion_time",
    ):
        key = getattr(fields, name)
        compare(grid[key], ref[name])
        compare(replay(plan[key])(galaxy), ref[name])
    compare(grid["sfr_surface_density"], ref["sfr_surface_density"])
    assert np.sum(np.asarray(grid[fields.sfr])) == pytest.approx(3)
    assert not np.array_equal(grid[plan.queries.star_formation(window="20 Myr").sfr], grid["sfr"])
    assert "sfr" not in Bin1D("r", nbins=2)(galaxy).queries.names()


def test_jeans_uses_particle_scales_before_shell_averages(galaxy):
    plan = Bin1D("r", edges=[0, 1, 2, 3])
    opts = dict(resolution_length="750 pc", resolution_mass="1e6 Msol", min_length_ratio=1.5)
    queries = plan.queries.jeans(**opts)
    gas = galaxy.gas
    ref = JeansAnalysis(plan, **opts)(gas)["profile"]
    grid = plan(gas)
    for name in ("jeans_mass", "jeans_length", "length_ratio", "mass_ratio", "unresolved_mass_fraction"):
        key = getattr(queries, name)
        compare(grid[key], ref[name])
        compare(replay(plan[key])(gas), ref[name])
    with pytest.raises(ValueError, match="gas"):
        plan(galaxy)["jeans_length"]


def test_spectroscopic_maps_have_explicit_hot_selection(galaxy):
    plan = xy()
    opts = dict(min_temperature="1e6 K", max_temperature="3e6 K")
    fields = plan.queries.spectroscopy(**opts)
    gas = galaxy.gas
    ref = SpectroscopicTemperature(plan, **opts)(gas)
    grid = plan(gas)
    for name in (
        "count",
        "mass",
        "spectroscopic_temperature",
        "mass_weighted_temperature",
        "emission_weighted_temperature",
        "velocity",
        "dispersion",
    ):
        key = getattr(fields, name)
        compare(grid[key], ref[name])
        compare(replay(plan[key])(gas), ref[name])
    assert np.sum(np.asarray(grid[fields.count])) == 2


def test_ppv_collapses_are_value_only_stages(galaxy):
    cube = PPVCube(xy(), [-5.0, 0.0, 1.0, 5.0])
    value = portable(cube(galaxy))
    mask = np.array([[True, False, False], [False, True, True]])
    compare(replay(cube.spectrum(mask=mask))(galaxy), ppv_spectrum(value, mask))
    compare(replay(cube.position_velocity("y", mask=mask))(galaxy), position_velocity(value, "y", mask))


def test_catalogue_checks_axis_order_before_measurement(galaxy):
    from pynbodyext.calculate import derived

    xy_plan = xy()
    fake = Bin1D("rxy", alias="x", edges=[0, 1]) @ Bin1D("y", edges=[0, 1])
    for name in ("sfr", "pixel_area", "los_velocity"):
        assert xy_plan.queries.describe(name)["available"]
        assert name not in fake.queries.names()
        assert not fake(galaxy).queries.describe(name)["available"]
    assert "sfr" not in Bin1D("r", nbins=2).queries.names()

    @derived(version=1, coordinates=(("x", "y"),), requires=("count",))
    def probe_xy_members(grid):
        return grid["count"]

    assert xy_plan.queries.describe(probe_xy_members())["available"]
    assert not (Bin1D("y") @ Bin1D("x")).queries.describe(probe_xy_members())["available"]


def test_photometry_selects_magnitudes_and_colors(galaxy):
    from pynbodyext.properties import StellarPhotometry

    stars = galaxy.star
    stars["blue"] = SimArray([10.0, 2.0, 4.0, 1.0], "W")
    stars["red"] = SimArray([2.0, 3.0, 1.0, 4.0], "W").in_units("erg s^-1")
    rings = Bin1D("rxy", edges=[0, 1, 2, 3], include_rightmost=True)
    old = StellarPhotometry(("blue", "red"), [0, 2, 4, 6], zero_points=(2, 1))(stars)
    q = rings.queries.photometry("blue", "red", zero_points=(2, 1))
    for i, field in enumerate(("blue", "red")):
        compare(rings(stars)[q.magnitude[field]], old["magnitude"][i])
    compare(replay(rings[q.color["blue", "red"]])(stars), old["color"][0])
    stars["B"] = np.array([-1000.0, 1000.0, 2000.0, 2000.0])
    compare(
        rings(stars)[rings.queries.photometry("B", magnitudes=True).magnitude["B"]],
        [-1000, 2000 - 2.5 * np.log10(2), np.nan],
    )


def test_isophote_preserves_pixel_geometry(galaxy):
    from pynbodyext.properties import isophote_shape

    stars = galaxy.star
    stars["pos"].units = "kpc"
    stars["mass"].units = "Msol"
    plan = Bin1D("x", edges=[0, 1, 4]) @ Bin1D("y", edges=[-1, 1, 3, 5])
    image = plan["mass.sum"](stars).image
    target = isophote_shape(
        SimArray(image.data, image.units),
        "1 Msol",
        x_edges=SimArray(image.x_edges, "kpc"),
        y_edges=SimArray(image.y_edges, "kpc"),
    )
    for d in (image.isophote("1 Msol"), replay(plan["mass.sum"].image.isophote("1 Msol"))(stars)):
        for name in target:
            compare(d[name], target[name])


def test_no_guessing_missing_inputs_or_tracer_history(galaxy):
    gas = galaxy.gas
    del galaxy.properties["time"]
    r = Bin1D("rxy", edges=[0.0, 1.0, 2.0])(gas)
    expected = np.asarray(gas["mass"].in_units("Msol")).reshape(2, 2).sum(axis=1)
    compare(np.asarray(r["gas_mass"].in_units("Msol")), expected)
    compare(np.asarray(r[r.queries.star_formation(gas_sfr_field="instant").gas_sfr]), [1, 5])
    with pytest.raises(ValueError):
        r["lensing_kappa"]
    with pytest.raises(ValueError):
        r["lensing_tangential_shear"]
    assert np.isfinite(r["delta_sigma"]).all()


def test_xray_band_map_keeps_table_dependency_and_orientation(galaxy):
    from pynbodyext.properties import XRayBands, xray_band_table

    gas = galaxy.gas
    table = xray_band_table([1e4, 1e8], [0.5, 2, 8], np.array([[1.0, 2.0], [2.0, 4.0]]))
    job = XRayBands(table, bins=xy())
    data = job(gas)
    im = job.image("soft", field="luminosity")
    saved = portable(replay(im)(gas))
    np.testing.assert_allclose(saved.data, data["bands"]["soft"]["luminosity"].T)
    assert saved.shape == (3, 2)
    assert saved.units == data["bands"]["soft"]["luminosity"].units
    assert replay(im.gini())(gas) == pytest.approx(saved.gini())
    with pytest.raises(ValueError, match="grid"):
        XRayBands(table).image("soft")
