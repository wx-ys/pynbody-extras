"""Star formation rates and spatially resolved comparisons of gas and young stars."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import InMemoryResultStore, ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties.star_formation import StarFormationHistory, StarFormationLaw, StarFormationRate
from pynbodyext.transforms import ShiftPosTo


@pytest.fixture
def galaxy():
    sim = pynbody.new(gas=3, star=6, dm=1)
    sim.properties["time"] = units.Unit("1 Gyr")
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim.gas["x"][:] = [0.5, 1, 2]
    sim.gas["mass"][:] = [1e9, 2e9, 3e9]
    sim.gas["instant"] = SimArray([0, 3e6, 6e6], "Msol Myr^-1")
    stars = sim.star
    stars["x"][:] = [0.25, 0.75, 1, 2, 1, 0]
    stars["z"][:] = 100.0  # radial profiles use current cylindrical radii
    stars["tform"] = SimArray([-1000.0, 125, 500, 750, 900, 1000], "Myr")
    stars["massform"] = SimArray(np.array([9.0, 1, 2, 3, 4, 5]) * 1e8, "Msol")
    stars["mass"][:] = np.asarray(stars["massform"]) / 2
    return sim


def test_nonuniform_history_includes_rightmost_and_omits_wind(galaxy):
    hist = StarFormationHistory([0, "500 Myr", 0.9, 1])(galaxy)
    np.testing.assert_array_equal(hist["count"], [1, 2, 2])
    np.testing.assert_allclose(hist["formed_mass"].in_units("Msol"), [1e8, 5e8, 9e8])
    np.testing.assert_allclose(hist["sfr"].in_units("Msol yr^-1"), [0.2, 1.25, 9])
    np.testing.assert_allclose(hist["cumulative_mass"].in_units("Msol"), [1e8, 6e8, 15e8])
    np.testing.assert_allclose(hist["cumulative_fraction"], [1 / 15, 0.4, 1])
    np.testing.assert_allclose(hist["time_edges"].in_units("Gyr"), [0, 0.5, 0.9, 1])
    assert float(hist["stellar_mass"].in_units("Msol")) == 7.5e8
    assert float(hist["t10"].in_units("Myr")) == pytest.approx(500)
    assert float(hist["t50"].in_units("Myr")) == pytest.approx(900)
    assert float(hist["t90"].in_units("Myr")) == pytest.approx(1000)
    expected = np.sqrt(np.average((np.array([0.2, 1.25, 9]) - 1.5) ** 2, weights=[5, 4, 1])) / 1.5
    assert hist["burstiness"] == pytest.approx(expected)
    np.testing.assert_allclose(hist["windows"].in_units("Myr"), [10, 50, 100, 500])
    np.testing.assert_allclose(hist["recent_sfr"].in_units("Msol yr^-1"), [50, 10, 9, 2.8])
    np.testing.assert_allclose(hist["recent_ssfr"].in_units("yr^-1"), np.array([50, 10, 9, 2.8]) / 7.5e8)


def test_history_axis_limits_never_change_recent_windows(galaxy):
    hist = StarFormationHistory([0.5, 0.75], windows=SimArray([100.0], "Myr"))(galaxy.star)
    np.testing.assert_allclose(hist["sfr"], [2])
    assert float(hist["t50"]) == 0.75
    np.testing.assert_allclose(hist["recent_sfr"], [9])
    assert float(hist["stellar_mass"]) == 7.5e8


def test_annuli_match_physical_positions_and_no_weight_returns_nan(galaxy):
    galaxy.properties.update(a=0.5, h=0.25)
    galaxy["pos"].units = "kpc a h^-1"
    galaxy["mass"].units = "Msol h^-1"
    galaxy.star["massform"].units = "Msol h^-1"
    calc = StarFormationHistory([0, 0.5, 1], radial_edges=[0, "2000 pc", 4, 5, 6], windows=[0.1])
    hist = calc(galaxy)
    np.testing.assert_allclose(hist["radial_edges"].in_units("kpc"), [0, 2, 4, 5, 6])
    np.testing.assert_array_equal(hist["count"], [[1, 1], [0, 2], [0, 1], [0, 0]])
    np.testing.assert_allclose(hist["formed_mass"], [[4e8, 2e9], [0, 2.4e9], [0, 1.2e9], [0, 0]])
    np.testing.assert_allclose(hist["t50"], [1, 0.9, 0.75, np.nan])
    np.testing.assert_allclose(hist["stellar_mass"], [1.2e9, 1.2e9, 6e8, 0])
    np.testing.assert_allclose(hist["recent_sfr"], [[20], [16], [0], [0]])
    np.testing.assert_allclose(hist["recent_ssfr"], [[20 / 1.2e9], [16 / 1.2e9], [0], [np.nan]])
    assert np.isnan(hist["burstiness"][-1])
    assert np.isnan(hist["cumulative_fraction"][-1]).all()


def test_scalar_rates_support_repeated_star_rows_and_explicit_current_mass(galaxy):
    selected = galaxy.star[[4, 5, 4, 0]]
    assert float(StarFormationRate()(selected).in_units("Msol yr^-1")) == pytest.approx(13)
    assert float(StarFormationRate(specific=True)(selected).in_units("Gyr^-1")) == pytest.approx(20)
    assert float(StarFormationRate(mass_field="mass")(selected)) == pytest.approx(6.5)
    del galaxy.star["massform"]
    with pytest.raises(KeyError, match="massform"):
        StarFormationRate()(galaxy)


def test_scalar_and_law_keep_temporal_and_spatial_reference_frame(galaxy):
    # One shared transform shifts the gas and stars toward the same origin.
    law = StarFormationLaw(Bin1D("x", edges=[-1, 0, 2]) @ Bin1D("y", edges=[-1, 1]), gas_sfr_field="instant")
    calc = Pipeline({"law": law, "rate": StarFormationRate(), "hist": StarFormationHistory([0, 1])}).transform(
        ShiftPosTo(np.array([1.0, 0.0, 0.0]))
    )
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(galaxy, store=store)
    hit = replay.run(galaxy, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(hit.value))
    np.testing.assert_allclose(galaxy.gas["x"], [0.5, 1, 2])
    law = data["law"]
    np.testing.assert_allclose(law["x_edges"], [-1, 0, 2])
    np.testing.assert_allclose(law["area"].in_units("kpc^2"), [[2], [4]])
    np.testing.assert_allclose(law["gas_surface_density"].in_units("Msol pc^-2"), [[500], [1250]])
    np.testing.assert_allclose(law["sfr_surface_density"].in_units("Msol yr^-1 kpc^-2"), [[2.5], [1]])
    np.testing.assert_allclose(law["depletion_time"].in_units("Gyr"), [[0.2], [1.25]])
    np.testing.assert_allclose(law["gas_sfr"].in_units("Msol yr^-1"), [[0], [9]])
    np.testing.assert_allclose(law["gas_sfr_surface_density"], [[0], [2.25]])
    np.testing.assert_allclose(law["gas_depletion_time"], [[np.nan], [5 / 9]])
    assert float(data["rate"]) == pytest.approx(law["sfr"].sum())
    assert float(data["rate"]) == pytest.approx(data["hist"]["recent_sfr"][2])


def test_law_uses_one_annular_grid_including_outer_edge(galaxy):
    calc = StarFormationLaw(Bin1D("rxy", edges=[0, 1, 2]), window="500 Myr")
    data = calc(galaxy)
    np.testing.assert_allclose(data["radial_edges"].in_units("kpc"), [0, 1, 2])
    np.testing.assert_allclose(data["area"].in_units("kpc^2"), np.pi * np.array([1, 3]))
    np.testing.assert_allclose(data["gas_mass"].in_units("Msol"), [1e9, 5e9])
    np.testing.assert_allclose(data["sfr"], [1, 1.8])
    assert "gas_sfr" not in data
    assert "gas_depletion_time" not in data


def test_no_stars_yields_zero_rates_and_undefined_fractions(galaxy):
    gas = galaxy.gas
    assert float(StarFormationRate()(gas)) == 0
    assert np.isnan(StarFormationRate(specific=True)(gas))
    hist = StarFormationHistory([0, 0.5, 1])(gas)
    np.testing.assert_allclose(hist["count"], [0, 0])
    np.testing.assert_allclose(hist["sfr"], [0, 0])
    assert np.isnan(hist["t50"])
    law = StarFormationLaw(Bin1D("rxy", edges=[0, 1, 2]))(gas)
    np.testing.assert_allclose(law["sfr"], [0, 0])
    assert np.isnan(law["depletion_time"]).all()


def test_zero_birth_time_and_full_window_count_initial_population(galaxy):
    galaxy.star["tform"][1] = 0
    with np.errstate(all="raise"):
        data = StarFormationHistory([0, 1], windows=[1])(galaxy)
    assert data["count"].tolist() == [5]
    np.testing.assert_allclose(data["recent_sfr"], [1.5])


def test_annular_law_handles_star_only_selection_and_empty_bins(galaxy):
    result = StarFormationLaw(Bin1D("rxy", edges=[0, 1, 2, 4]))(galaxy.star)
    np.testing.assert_array_equal(result["gas_mass"], [0, 0, 0])
    np.testing.assert_array_equal(result["sfr"], [5, 4, 0])
    np.testing.assert_allclose(result["depletion_time"], [0, 0, np.nan])


def test_explicit_observation_time_and_custom_fields(galaxy):
    del galaxy.properties["time"]
    galaxy.star["birth"] = galaxy.star["tform"].in_units("yr")
    galaxy.star["initial"] = galaxy.star["massform"].in_units("kg")
    with pytest.raises(ValueError, match="time"):
        StarFormationRate()(galaxy)
    rate = StarFormationRate(SimArray(0.5, "Gyr"), now="1 Gyr", time_field="birth", mass_field="initial")
    assert float(rate(galaxy)) == pytest.approx(2.8)
    history = StarFormationHistory([0, 0.5, 0.9, 1], now="1 Gyr", time_field="birth")
    np.testing.assert_array_equal(history(galaxy)["count"], [1, 2, 2])


def test_negative_scale_factors_are_masked_before_cosmological_conversion():
    sim = pynbody.new(star=4)
    sim.properties.update(omegaM0=0.3, omegaL0=0.7, h=0.7, a=1)
    sim["mass"] = SimArray([50, 40, 3, 2], "Msol")
    sim["aform"] = SimArray([-1, 0, 0.5, 1.0], "1")
    now = pynbody.analysis.cosmology.age(sim)
    with np.errstate(divide="raise", invalid="raise"):
        calc = StarFormationHistory([0, now], mass_field="mass", now=now)
        data = calc(sim)
    np.testing.assert_array_equal(data["count"], [2])
    assert float(data["stellar_mass"]) == 5
    assert float(data["t50"]) == pytest.approx(pynbody.analysis.cosmology.age(sim, z=1))


def test_law_on_an_indexed_mixed_family_includes_repeated_stars_and_gas(galaxy):
    sim = galaxy[[1, 1, 0, 8, 7, 7]]
    bins = Bin1D("rxy", edges=[0, 1, 2])
    data = StarFormationLaw(bins, gas_sfr_field="instant")(sim)
    np.testing.assert_allclose(data["gas_mass"], [1e9, 4e9])
    np.testing.assert_allclose(data["gas_sfr"], [0, 6])
    np.testing.assert_allclose(data["sfr"], [5, 8])


def test_no_assumptions_about_time_or_mass_units(galaxy):
    galaxy.star["tform"].units = "1"
    with pytest.raises(units.UnitsException):
        StarFormationRate()(galaxy)
    galaxy.star["tform"].units = "Myr"
    galaxy.star["massform"].units = "kpc"
    with pytest.raises(units.UnitsException):
        StarFormationRate()(galaxy)


@pytest.mark.parametrize("name,value", [("massform", -1), ("tform", np.nan), ("massform", np.inf), ("tform", 1500)])
def test_invalid_particles(galaxy, name, value):
    galaxy.star[name][0] = value
    with pytest.raises(ValueError, match=name):
        StarFormationRate()(galaxy)


@pytest.mark.parametrize(
    "calc",
    [
        lambda: StarFormationRate(window=0),
        lambda: StarFormationRate(window=-1),
        lambda: StarFormationRate(specific="yes"),
        lambda: StarFormationRate(time_field=""),
        lambda: StarFormationHistory([0, 1, 1]),
        lambda: StarFormationHistory([0]),
        lambda: StarFormationHistory([-1, 1]),
        lambda: StarFormationHistory([0, 1], windows=[np.inf]),
        lambda: StarFormationHistory([0, 1], radial_edges=[0, 0]),
        lambda: StarFormationLaw(Bin1D("r", edges=[0, 1])),
        lambda: StarFormationLaw(Bin1D("rxy", edges=[0, 1]).filter(FamilyFilter("star"))),
        lambda: StarFormationLaw(Bin1D("rxy", edges=[0, 1]).transform(ShiftPosTo(np.array([0.0, 1.0, 0.0])))),
    ],
)
def test_bad_parameters(galaxy, calc):
    with pytest.raises(ValueError):
        calc()(galaxy)


def test_gadget_uses_initial_mass_and_recovers_instantaneous_sfr(subfind):
    halo = subfind.halos()[0]
    now = float(halo.properties["time"].in_units("Gyr"))
    times = np.asarray(halo.star["tform"].in_units("Gyr"), dtype=float)
    masses = np.asarray(halo.star["InitialMass"].in_units("Msol"), dtype=float)
    hist = StarFormationHistory([0, 0.4, 0.8, now], mass_field="InitialMass")(halo)
    assert hist["count"].sum() == len(times)
    np.testing.assert_allclose(np.dot(hist["sfr"], np.diff([0, 0.4, 0.8, now])) * 1e9, masses.sum(), rtol=1e-6)
    np.testing.assert_allclose(hist["recent_sfr"][2], masses[times >= now - 0.1].sum() / 1e8, rtol=1e-6)
    grid = Bin1D("x", nbins=6) @ Bin1D("y", nbins=5)
    law = StarFormationLaw(grid, mass_field="InitialMass", gas_sfr_field="StarFormationRate")(halo)
    np.testing.assert_allclose(law["sfr"].sum(), hist["recent_sfr"][2], rtol=1e-6)
    instantaneous = np.asarray(halo.gas["StarFormationRate"].in_units("Msol yr^-1"), dtype=float)
    np.testing.assert_allclose(law["gas_sfr"].sum(), instantaneous.sum(), rtol=1e-6)
