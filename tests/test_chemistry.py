"""Abundance ratios, elemental budgets and stellar ages."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.chemistry import ChemicalEvolution


@pytest.fixture
def galaxy():
    sim = pynbody.new(star=5, gas=2, dm=1)
    sim.properties["time"] = units.Unit("2 Gyr")
    sim["mass"].units, sim["pos"].units = "Msol", "kpc"
    sim.star["mass"][:] = [1, 3, 4, 2, 8]
    sim.star["x"][:] = [0, 1, 2, 3, 4]
    sim.star["z"][:] = [0, 0, 0, 4, 0]
    sim.star["tform"] = SimArray([2000.0, 1500, 1000, 0, -2000], "Myr")
    sim.star["H"] = np.full(5, 0.5)
    sim.star["Fe"] = np.array([0.0001, 0.001, 0.01, 0, 0.001])
    sim.star["O"] = np.array([0.01, 0.01, 0, 0.01, 0.001])
    sim.star["metals"] = np.array([0.02, 0.04, 0.08, 0.02, 0.02])
    sim.gas["mass"][:] = [1, 2]
    sim.gas["x"][:] = [1, 2]
    sim.gas["H"] = np.full(2, 0.5)
    sim.gas["Fe"] = np.array([0, 0.001])
    sim.gas["O"] = np.array([0.01, 0.01])
    return sim


def test_logarithmic_means_and_slopes_exclude_zeros_only_from_affected_ratio(galaxy):
    calc = ChemicalEvolution([0, "2000 pc", 3], metallicity_field="metals", solar_fe_h=0.002, solar_o_fe=10)
    with np.errstate(divide="raise", invalid="raise"):
        result = calc(galaxy)
    np.testing.assert_array_equal(result["count"], [2, 2])
    np.testing.assert_allclose(result["mass"].in_units("Msol"), [4, 6])
    np.testing.assert_allclose(result["iron_mass"], [0.0031, 0.04])
    np.testing.assert_allclose(result["oxygen_mass"], [0.04, 0.02])
    np.testing.assert_allclose(result["metal_mass"], [0.14, 0.36])
    np.testing.assert_allclose(result["metallicity"], [0.035, 0.06])
    np.testing.assert_allclose(result["fe_h"], [-0.25, 1.0])
    np.testing.assert_allclose(result["o_fe"], [0.25, np.nan])
    np.testing.assert_array_equal(result["fe_h_count"], [2, 1])
    np.testing.assert_array_equal(result["o_fe_count"], [2, 0])
    assert float(result["fe_h_gradient"].in_units("kpc^-1")) == pytest.approx(1)
    assert float(result["o_fe_gradient"]) == pytest.approx(-1)
    fit = np.polyfit([0, 1, 2, 3], np.log10([2, 4, 8, 2]), deg=1, w=np.sqrt([1, 3, 4, 2]))
    assert float(result["metallicity_gradient"]) == pytest.approx(fit[0])


def test_stellar_ages_use_present_population_and_exclude_negative_births(galaxy):
    calc = ChemicalEvolution([0, 4], age_edges=[0, "500 Myr", 1, 2], metallicity_field="metals")
    data = calc(galaxy)
    assert data["count"].sum() == 4
    np.testing.assert_allclose(data["age_edges"].in_units("Gyr"), [0, 0.5, 1, 2])
    age = data["age_profile"]
    np.testing.assert_array_equal(age["count"], [1, 1, 2])
    np.testing.assert_allclose(age["mass"], [1, 3, 6])
    np.testing.assert_allclose(age["metallicity"], [0.02, 0.04, 0.06])
    assert age["iron_mass"].sum() == pytest.approx(data["iron_mass"].sum())
    narrow = ChemicalEvolution([0, 4], age_edges=[0, 1])(galaxy)
    np.testing.assert_array_equal(narrow["count"], [4])
    np.testing.assert_array_equal(narrow["age_profile"]["count"], [3])
    sphere = ChemicalEvolution([0, 4], age_edges=[0, 2], cylindrical=False)(galaxy)
    assert sphere["count"].sum() == 3


def test_repeated_gas_selection_and_zero_iron(galaxy):
    gas = galaxy.gas[[1, 1, 0]]
    result = ChemicalEvolution([0, 1.5, 2], family="gas")(gas)
    np.testing.assert_allclose(result["mass"], [1, 4])
    np.testing.assert_array_equal(result["fe_h_count"], [0, 2])
    assert np.isnan(result["fe_h"][0]) and np.isnan(result["fe_h_gradient"])
    assert "metal_mass" not in result


def test_young_stars_exactly_on_age_edges_at_late_times(galaxy):
    galaxy.star["tform"][:] = [10000, 9900, 9800, 9700, 9000]
    result = ChemicalEvolution([0, 4], age_edges=[0, "100 Myr", "200 Myr", "300 Myr"], now="10 Gyr")(galaxy)
    np.testing.assert_array_equal(result["age_profile"]["count"], [1, 1, 2])
    np.testing.assert_allclose(result["age_profile"]["mass"], [1, 3, 6])


def test_empty_family_and_zero_weights(galaxy):
    calc = ChemicalEvolution([0, 3], age_edges=[0, 2], now="2 Gyr")
    galaxy.star["mass"][:] = 0
    for view in (galaxy.gas, galaxy):
        result = calc(view)
        assert result["mass"].sum() == 0
        assert np.isnan(result["fe_h"]).all() and np.isnan(result["o_fe_gradient"])
        assert np.isnan(result["age_profile"]["o_fe"]).all()


def test_replay_preserves_solar_reference_and_cosmological_units(galaxy):
    galaxy.properties.update(a=0.5, h=0.25)
    galaxy["mass"].units, galaxy["pos"].units = "Msol h^-1", "kpc a h^-1"
    calc = ChemicalEvolution(SimArray([0.0, 6000], "pc"), age_edges=[0, 2], solar_fe_h=0.002)
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    codec = ValueCodec(portable_only=True)
    result = codec.decode(codec.encode(replay(galaxy)))
    np.testing.assert_allclose(result["radial_edges"].in_units("kpc"), [0, 6])
    np.testing.assert_allclose(result["mass"].in_units("Msol"), [40])
    np.testing.assert_allclose(result["fe_h"], [3 / 8])
    assert float(result["fe_h_gradient"].in_units("kpc^-1")) == pytest.approx(0.5)


@pytest.mark.parametrize("field,value", [("H", -1), ("Fe", np.nan), ("O", 1.2), ("mass", -1)])
def test_invalid_data_outside_bins_is_rejected(galaxy, field, value):
    galaxy.star[field][-1] = value
    with pytest.raises(ValueError):
        ChemicalEvolution([0, 1])(galaxy)


@pytest.mark.parametrize(
    "options", [{"solar_fe_h": 0}, {"solar_o_fe": np.inf}, {"family": "dm"}, {"family": "gas", "age_edges": [0, 1]}]
)
def test_invalid_parameters(galaxy, options):
    with pytest.raises(ValueError):
        ChemicalEvolution([0, 2], **options)(galaxy)


def test_real_element_budgets_and_stellar_ages(subfind):
    halo = subfind.halos()[0]
    calc = ChemicalEvolution([0, 1e6], metallicity_field="metals", age_edges=[0, 14])
    data = calc(halo)
    mass = np.asarray(halo.star["mass"].in_units("Msol"), dtype=float)
    expected = mass @ np.asarray(halo.star["metals"], dtype=float)
    np.testing.assert_allclose(data["age_profile"]["metal_mass"], [expected], rtol=1e-6)
    count = np.count_nonzero((halo.star["O"] > 0) & (halo.star["Fe"] > 0))
    assert 0 < int(data["o_fe_count"][0]) == count < len(halo.star)
