"""Pressure support, enclosed mass, baryon retention and cooling."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import ParamSum
from pynbodyext.properties.equilibrium import HaloEquilibrium


@pytest.fixture
def halo():
    sim = pynbody.new(gas=4, star=1, dm=2)
    sim["mass"].units, sim["pos"].units = "Msol", "kpc"
    sim.dm["x"][:] = [0, 1]
    sim.dm["mass"][:] = [8, 10]
    sim.star["x"][:] = [0.25]
    sim.star["mass"][:] = 1
    gas = sim.gas
    gas["x"][:] = [0.25, 1, 2.25, 4]
    gas["mass"][:] = [1, 2, 3, 40]
    gas["rho"] = SimArray([2.0] * 4, "Msol kpc^-3")
    gas["pressure"] = SimArray([9.5, 8.5, 7, 6], "Msol kpc^-1 Gyr^-2")
    gas["tcool"] = SimArray([100.0, 300, 500, 400], "Myr")
    return sim


def test_half_open_baryon_budgets_and_linear_pressure_on_irregular_shells(halo):
    calc = HaloEquilibrium(
        [0, 1, 2, 4], cosmic_baryon_fraction=0.2, pressure_field="pressure", cooling_time_field="tcool"
    )
    data = calc(halo)
    r = np.array([0.5, 1.5, 3])
    enclosed = np.array([10.0, 22, 25])
    G = units.G.in_units("kpc^3 Msol^-1 Gyr^-2")
    np.testing.assert_allclose(data["radius"].in_units("kpc"), r)
    np.testing.assert_allclose(data["enclosed_mass"].in_units("Msol"), enclosed)
    np.testing.assert_allclose(data["enclosed_gas_mass"], [1, 3, 6])
    np.testing.assert_allclose(data["enclosed_stellar_mass"], [1, 1, 1])
    np.testing.assert_allclose(data["baryon_fraction"], [2, 4, 7] / enclosed)
    np.testing.assert_allclose(data["baryon_retention"], [2, 4, 7] / enclosed / 0.2)
    hydrostatic = r**2 / (2 * G)
    np.testing.assert_allclose(data["hydrostatic_mass"].in_units("Msol"), hydrostatic)
    np.testing.assert_allclose(data["pressure_support"], hydrostatic / enclosed)
    free_fall = np.sqrt(2 * r**3 / (G * enclosed))
    np.testing.assert_allclose(data["free_fall_time"].in_units("Gyr"), free_fall)
    np.testing.assert_allclose(data["cooling_to_free_fall"], [0.1, 0.3, 0.5] / free_fall)


def test_midpoint_mass_excludes_exterior_particles_and_retains_interior_below_first_edge(halo):
    halo.gas["x"][1] = 1.75
    halo.gas["pressure"][2] = 11.5
    data = HaloEquilibrium([1, 2, 4], cosmic_baryon_fraction=0.2, pressure_field="pressure")(halo)
    np.testing.assert_array_equal(data["midpoint_mass"], [20, 25])
    np.testing.assert_array_equal(data["enclosed_mass"], [22, 25])
    assert (data["hydrostatic_mass"] < 0).all()
    np.testing.assert_allclose(data["pressure_support"], np.asarray(data["hydrostatic_mass"]) / [20, 25])


def test_volume_weighted_pressure_and_mass_weighted_cooling(halo):
    gas = halo.gas
    gas["rho"][1] = 8
    gas["u"] = SimArray([10.0, 40, 100, 100], "km^2 s^-2")
    gas["loss"] = SimArray([0.0, 2, -1, 3], "km^2 s^-2 Myr^-1")
    calc = HaloEquilibrium([0, 2, 4], gamma=1.5, cosmic_baryon_fraction=0.25, cooling_rate_field="loss")
    with np.errstate(divide="raise", invalid="raise"):
        data = calc(halo)
    np.testing.assert_allclose(data["density"].in_units("Msol kpc^-3"), [4, 2])
    np.testing.assert_allclose(data["pressure"].in_units("Msol kpc^-3 km^2 s^-2"), [60, 100])
    np.testing.assert_allclose(data["cooling_mass_fraction"], [2 / 3, 0])
    np.testing.assert_allclose(data["cooling_time"].in_units("Myr"), [20, np.nan])


def test_no_derivative_bridges_missing_shells(halo):
    data = HaloEquilibrium([0, 1, 2, 2.1, 4], pressure_field="pressure", cosmic_baryon_fraction=0.2)(halo)
    np.testing.assert_array_equal(np.isnan(data["pressure_support"]), [False, False, True, True])
    assert np.isnan(data["pressure"][2])
    one = HaloEquilibrium([0, 4], pressure_field="pressure", cosmic_baryon_fraction=0.2)(halo)
    assert np.isnan(one["hydrostatic_mass"][0])


def test_zero_mass_and_absent_gas(halo):
    calc = HaloEquilibrium([0, 1, 2], cosmic_baryon_fraction=0.2, pressure_field="pressure", cooling_time_field="tcool")
    with np.errstate(divide="raise", invalid="raise"):
        data = calc(halo.dm)
        np.testing.assert_array_equal(data["baryon_retention"], [0, 0])
        assert np.isnan(data["pressure"]).all() and np.isnan(data["cooling_to_free_fall"]).all()
        halo["mass"][:] = 0
        empty = calc(halo)
        for key in ("free_fall_time", "baryon_fraction", "hydrostatic_mass", "cooling_time"):
            assert np.isnan(empty[key]).all()


def test_indexed_view_cosmology_and_calculated_edges_survive_replay(halo):
    halo.properties.update(a=0.5, h=0.25)
    halo["pos"].units, halo["mass"].units = "kpc a h^-1", "Msol h^-1"
    halo["width"] = SimArray(np.zeros(len(halo)), "pc")
    halo.gas["width"][1] = 2000
    view = halo[[0, 0, 1]]
    calc = HaloEquilibrium([0, ParamSum("width"), "4 kpc"], cosmic_baryon_fraction=0.2, pressure_field="pressure")
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(replay(view)))
    np.testing.assert_allclose(data["radial_edges"].in_units("kpc"), [0, 2, 4])
    np.testing.assert_allclose(data["enclosed_mass"].in_units("Msol"), [8, 16])
    np.testing.assert_allclose(data["enclosed_gas_mass"], data["enclosed_mass"])


@pytest.mark.parametrize(
    "options",
    [
        {"cosmic_baryon_fraction": 0},
        {"cosmic_baryon_fraction": 1.01},
        {"mean_molecular_weight": np.nan},
        {"pressure_field": "pressure", "mean_molecular_weight": 0.6},
        {"gamma": 1},
        {"cooling_time_field": "tcool", "cooling_rate_field": "loss"},
    ],
)
def test_inconsistent_models_are_rejected(halo, options):
    with pytest.raises(ValueError):
        HaloEquilibrium([0, 2], **{"cosmic_baryon_fraction": 0.2, **options})(halo)


def test_pressure_requires_correct_physical_units(halo):
    with pytest.raises(units.UnitsException):
        HaloEquilibrium([0, 1], cosmic_baryon_fraction=0.2, pressure_field="rho")(halo)


def test_midpoint_ties_and_missing_inner_mass(halo):
    halo.dm["x"][:] = [0.5, 1.5]
    halo.gas["x"][:] = [0.5, 1.5, 3, 4]
    halo.star["x"][:] = 1
    data = HaloEquilibrium([0, 1, 2, 4], cosmic_baryon_fraction=0.2, pressure_field="pressure")(halo)
    np.testing.assert_allclose(data["midpoint_mass"], [0, 10, 22])
    np.testing.assert_allclose(data["enclosed_mass"], [9, 22, 25])
    assert np.isnan(data["free_fall_time"][0]) and np.isnan(data["pressure_support"][0])


def test_real_mixed_halo_recovers_total_mass_and_ideal_gas_pressure(subfind):
    h = subfind.halos()[0]
    mu = 0.6
    data = HaloEquilibrium(["0 kpc", "1e6 kpc"], cosmic_baryon_fraction=0.16, mean_molecular_weight=mu)(h)
    np.testing.assert_allclose(
        data["enclosed_mass"], [np.asarray(h["mass"].in_units("Msol"), dtype=float).sum()], rtol=1e-6
    )
    temp = np.asarray(h.gas["temp"].in_units("K"), dtype=float)
    mass = np.asarray(h.gas["mass"].in_units("g"), dtype=float)
    volume = mass / np.asarray(h.gas["rho"].in_units("g cm^-3"), dtype=float)
    expected = units.k.in_units("erg K^-1") * (mass @ temp) / (mu * units.m_p.in_units("g") * volume.sum())
    np.testing.assert_allclose(data["pressure"].in_units("erg cm^-3"), [expected], rtol=1e-6)
