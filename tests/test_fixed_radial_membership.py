"""Fixed radial bins use field coordinates even when a full-precision norm differs."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.properties import (
    CGMProfile,
    ChemicalEvolution,
    DirectionalCGM,
    DirectionalShocks,
    FreeFallProfile,
    HaloEquilibrium,
    ParamSum,
    RadialMassFlux,
    RadialTransport,
    SpectroscopicTemperature,
    StarFormationHistory,
    StellarPhotometry,
    WindProfile,
)


def _sample(family, pos, unit="kpc", dtype=np.float32):
    sim = pynbody.new(**{family: len(pos)})
    del sim["pos"]
    sim["pos"] = SimArray(np.array(pos, dtype=dtype), unit)
    sim["mass"].units, sim["vel"].units = "Msol", "kpc Gyr^-1"
    sim["mass"][:] = 1
    return sim


@pytest.mark.parametrize("projected", [True, False])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("magnitudes", [True, False])
def test_growth_curve_and_binned_light_use_independent_orders(projected, dtype, magnitudes):
    # The first distance rounds up to one in float32. Last edge included,
    # exterior light retained in the growth curve.
    star = _sample("star", [[0.28, 0.96, 0], [0.5, 0, 0], [2, 0, 0], [0.1, 0, 0], [3, 0, 0]], dtype=dtype)
    star["blue"] = SimArray([-5, 0, 0, 0, 0] if magnitudes else [100, 1, 1, 1, 1], "1" if magnitudes else "W")
    edges = [0.25, 1, 2]
    grid = Bin1D("rxy" if projected else "r", edges=edges)(star)
    query = grid.queries.photometry("blue", magnitudes=magnitudes)
    calc = StellarPhotometry(("blue",), edges, magnitudes=magnitudes, projected=projected)
    out = CalculatorBase.from_key(calc.signature_key)(star)
    np.testing.assert_array_equal(out["count"], grid["count"])
    np.testing.assert_allclose(out["magnitude"][0], grid[query.magnitude["blue"]], rtol=1e-14)
    expected = np.hypot(*np.asarray(star["pos"][0, :2], dtype=float))
    np.testing.assert_allclose(out["r50"], [expected], rtol=1e-15)


def test_stellar_profiles_scale_in_double_before_testing_a_kpc_edge():
    star = _sample("star", [[100, 0, 0]], unit="pc")
    for field in ("H", "Fe", "O"):
        star[field] = np.array([0.01])
    star["tform"] = SimArray([0.5], "Gyr")
    edges = [0, 0.05, 0.1]
    history = StarFormationHistory([0, 1], radial_edges=edges, mass_field="mass", now="1 Gyr")
    result = Pipeline(
        {"history": history, "chemical": ChemicalEvolution(edges), "light": StellarPhotometry(("mass",), edges)}
    )(star)
    counts = Bin1D("rxy", edges=[0, 50, 100])["count"](star)
    np.testing.assert_array_equal(result["history"]["count"][:, 0], counts)
    for field in ("chemical", "light"):
        np.testing.assert_array_equal(result[field]["count"], counts)


@pytest.mark.parametrize("dynamic", [True, False])
def test_stellar_profile_edges_and_coordinates_scale_with_the_same_precision(dynamic):
    star = _sample("star", [[1, 2, 0], [0, 0, 0]], unit="pc a h^-1")
    star.properties.update(a=0.5, h=0.25)
    for field in ("H", "Fe", "O"):
        star[field] = np.full(2, 0.01)
    star["tform"] = SimArray([0.5, 0.5], "Gyr")
    b = float(star["rxy"][0])
    edges = [0, ParamSum("rxy"), "10 pc"] if dynamic else SimArray(np.array([0, b, 5], "f4"), star["pos"].units)
    history = StarFormationHistory([0, 1], radial_edges=edges, mass_field="mass", now="1 Gyr")
    job = Pipeline(
        {"history": history, "chemical": ChemicalEvolution(edges), "light": StellarPhotometry(("mass",), edges)}
    )
    result = CalculatorBase.from_key(job.signature_key)(star)
    counts = Bin1D("rxy", edges=[0, b, 5])["count"](star)
    for value in result.values():
        np.testing.assert_array_equal(value["count"].ravel(), counts)
        np.testing.assert_array_equal(value["radial_edges"], [0, b * 0.002, 0.01])


def test_shell_flux_and_winds_use_r_for_selection_and_double_norm_for_speed():
    gas = _sample("gas", [[1, 2, 0], [0, 0, 0]])
    gas["vel"][:] = [[1, 2, 0], [99, 99, 99]]
    b = float(gas["r"][0])
    edges = [0, b, 2 * b]
    expected = np.sqrt(5.0) / b
    with np.errstate(divide="raise", invalid="raise"):
        rates = RadialTransport(edges)(gas)["mass_flux"][:, 0].in_units("Msol Gyr^-1")
        out = WindProfile(edges, hubble_rate="1 Gyr^-1")(gas)
        single = [
            float(RadialMassFlux(lo, hi)(gas).in_units("Msol Gyr^-1"))
            for lo, hi in zip(edges[:-1], edges[1:], strict=True)
        ]
    np.testing.assert_allclose(rates, [0, expected], rtol=2e-15)
    np.testing.assert_allclose(single, rates, rtol=2e-15)
    np.testing.assert_allclose(out["mass_flux"].sum(axis=1).in_units("Msol Gyr^-1"), 2 * rates, rtol=2e-15)


def test_directional_membership_matches_spherical_bins_and_shock_review():
    gas = _sample("gas", [[0.5, 1, 0], [1, 2, 0]], unit="pc a h^-1")
    gas.properties.update(a=0.5, h=0.25)
    gas["temp"] = SimArray([100, 1100 / 3], "K")
    gas["rho"] = SimArray([1, 3], "1e-24 g cm^-3")
    gas["p"] = SimArray([1.0, 11], "6e-15 erg cm^-3")
    b = float(gas["r"][1])
    edges = [0, b, 2 * b]
    source = DirectionalCGM(edges, [[1, 0, 0]], [1])
    counts = Bin1D("r", edges=edges, include_rightmost=False)["count"](gas)
    result = Pipeline({"source": source, "shock": DirectionalShocks(source, frame="halo")})(gas)
    np.testing.assert_array_equal(result["source"]["count"][:, 0], counts)
    np.testing.assert_array_equal(result["shock"]["valid"], [True])
    np.testing.assert_allclose(result["shock"]["candidate_radius"], [b * 0.002], rtol=1e-15)


@pytest.mark.parametrize("labelled", [False, True])
def test_identical_composite_units_never_move_a_shell_boundary(labelled):
    # This is the scaled length unit in gadget1.snap. In pynbody 2.8.0,
    # unit.ratio(unit) returns 0.9999999999999999.
    gas = _sample("gas", [[1, 0, 0], [2, 0, 0]], unit="1000.0000000000001 kpc")
    gas["vel"][:, 0] = 1
    gas["temp"] = SimArray([1e7, 1e7], "K")
    gas["rho"] = SimArray([1.0, 1.0], "Msol kpc^-3")
    gas["p"] = SimArray([1.0, 1.0], "Msol kpc^-1 Gyr^-2")
    for key in ("ne", "nH"):
        gas[key] = SimArray([1.0, 1.0], "cm^-3")
    edges = SimArray([0.0, 1.0, 2.0], gas["pos"].units) if labelled else [0, 1, 2]
    grid = Bin1D("r", edges=edges, include_rightmost=False)(gas)
    job = Pipeline(
        {
            "cgm": CGMProfile(edges),
            "spectra": SpectroscopicTemperature(radial_edges=edges, min_temperature=1e6),
            "direction": DirectionalCGM(edges, [[1, 0, 0]], [1]),
            "equilibrium": HaloEquilibrium(edges, cosmic_baryon_fraction=0.2, pressure_field="p"),
            "free_fall": FreeFallProfile([0, 2, 4]),
            "transport": RadialTransport(edges),
        }
    )
    data = CalculatorBase.from_key(job.signature_key)(gas)
    np.testing.assert_array_equal(grid["count"], [0, 1])
    for key in ("cgm", "spectra", "direction"):
        np.testing.assert_array_equal(data[key]["count"][:, 0], grid["count"])
    np.testing.assert_array_equal(data["equilibrium"]["enclosed_mass"], [0, 1])
    np.testing.assert_array_equal(data["free_fall"]["enclosed_mass"], [0, 2])
    np.testing.assert_allclose(data["transport"]["mass_flux"][:, 0].in_units("Msol Gyr^-1"), [0, 0.001])
    upper = edges[1] if not labelled else SimArray(1.0, gas["pos"].units)
    assert RadialMassFlux(0, upper)(gas) == 0


@pytest.mark.data
@pytest.mark.filterwarnings("ignore:Run out of block names in the config file:RuntimeWarning")
@pytest.mark.parametrize("snapshot", ["gadget1.snap", "gadget3/data/subhalos_103/subhalo_103"])
def test_gadget_measured_counts_on_exact_particle_quantiles(snapshot):
    sim = pynbody.load("testdata/" + snapshot)
    for field, family in (("rxy", sim.star), ("r", sim.star), ("r", sim.gas)):
        stellar = len(family.star) == len(family)
        edges = np.quantile(np.asarray(family[field], dtype=float), np.linspace(0, 1, 41), method="nearest")
        grid = Bin1D(field, edges=edges, include_rightmost=stellar)(family)
        if stellar:
            physical = edges * family["pos"].units.ratio("kpc", **family.conversion_context())
            measured = StellarPhotometry(("mass",), physical, projected=field == "rxy")(family)
            np.testing.assert_array_equal(measured["count"], grid["count"])
        else:
            measured = DirectionalCGM(edges, np.eye(3), np.ones(3), field="mass", field_units="Msol")(family)
            np.testing.assert_array_equal(measured["count"].sum(axis=1), grid["count"])
            expected = grid["mass.sum"].in_units("Msol", **family.conversion_context())
            np.testing.assert_allclose(measured["mass"].sum(axis=1), expected, rtol=1e-12)
