"""Gas budgets and mass-weighted thermodynamics across radial shells and temperature phases."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum
from pynbodyext.properties.cgm import CGMProfile


@pytest.fixture
def particles():
    sim = pynbody.new(gas=6, dm=1)
    sim["pos"].units = "kpc"
    sim["mass"].units = "Msol"
    gas = sim.gas
    gas["pos"][:] = [[0, 0, 0], [1.5, 0, 0], [2, 0, 0], [0, -3, 0], [0, 0, -3.5], [6, 0, 0]]
    gas["mass"][:] = [1, 3, 2, 1, 4, 10]
    gas["rho"] = SimArray([0.5, 3, 2 / 3, 0.2, 4, 10], "Msol kpc^-3")
    gas["temp"] = SimArray([1e4, 3e4, 1e5, 1e6, 1e5, 1e4], "K")
    gas["ne"] = SimArray([1.0, 8, 27, 1, 0, 1], "cm^-3")
    gas["nH"] = SimArray([2.0, 1, 1, 0, 3, 1], "cm^-3")
    return sim


def test_shells_include_the_origin_and_cuts_belong_to_the_hotter_phase(particles):
    calc = CGMProfile([0, 2, 4, 6], temperature_cuts=[1e5, 1e6])
    with np.errstate(divide="raise", invalid="raise"):
        data = calc(particles.gas)
    np.testing.assert_array_equal(data["count"], [[2, 0, 0], [0, 2, 1], [0, 0, 0]])
    np.testing.assert_allclose(data["mass"].in_units("Msol"), [[4, 0, 0], [0, 6, 1], [0, 0, 0]])
    np.testing.assert_allclose(data["volume"].in_units("kpc^3"), [[3, 0, 0], [0, 4, 5], [0, 0, 0]])
    missing = [np.nan] * 3
    np.testing.assert_allclose(data["mass_fraction"], [[1, 0, 0], [0, 6 / 7, 1 / 7], missing])
    np.testing.assert_allclose(data["volume_fraction"], [[1, 0, 0], [0, 4 / 9, 5 / 9], missing])
    em = np.array([[12, 0, 0], [0, 81, 0], [0, 0, 0]]) * units.kpc.in_units("cm") ** 3
    np.testing.assert_allclose(data["emission_measure"].in_units("cm^-3"), em)
    np.testing.assert_allclose(
        data["temperature"].in_units("K"), [[25000, np.nan, np.nan], [np.nan, 1e5, 1e6], missing]
    )
    # Compute entropy particle by particle. A neutral particle has no electron entropy proxy.
    expected = np.array([[8125, np.nan, np.nan], [np.nan, np.nan, 1e6], missing]) * units.k.in_units("keV K^-1")
    np.testing.assert_allclose(data["entropy"].in_units("keV cm^2"), expected)
    assert "cooling_time" not in data and "cooling_mass_fraction" not in data


def test_unphased_profile_repeated_rows_and_overridden_field_units(particles):
    gas = particles.gas
    gas["electrons"] = gas["ne"].in_units("m^-3")
    gas["nuclei"] = gas["nH"].in_units("m^-3")
    gas["T"] = gas["temp"].in_units("1000 K")
    selected = gas[[1, 1, 0, 2]]
    calc = CGMProfile([0, 2, 4], electron_field="electrons", hydrogen_field="nuclei", temperature_field="T")
    data = calc(selected)
    assert data["temperature_cuts"].shape == (0,)
    np.testing.assert_allclose(data["temperature"], [[19e4 / 7], [1e5]])
    phased = CGMProfile([0, 2, 4], temperature_cuts=[2e4, 1e5])(selected)
    for key in ("count", "mass", "volume", "emission_measure"):
        np.testing.assert_allclose(data[key], np.asarray(phased[key]).sum(axis=1, keepdims=True))


def test_cooling_times_are_mass_weighted_in_gyr(particles):
    gas = particles.gas
    gas["tcool"] = SimArray([100.0, 300, 200, 100, 500, 1], "Myr")
    data = CGMProfile([0, 2, 4, 6], cooling_time_field="tcool")(gas)
    np.testing.assert_allclose(data["cooling_time"].in_units("Gyr"), [[0.25], [2.5 / 7], [np.nan]])
    np.testing.assert_allclose(data["cooling_mass_fraction"], [[1], [1], [np.nan]])


def test_positive_specific_losses_exclude_heating_and_report_the_cooling_mass_fraction(particles):
    gas = particles.gas
    gas["heat"] = SimArray([100.0, 600, 200, 100, 500, 1], "erg g^-1")
    gas["loss"] = SimArray([0.0, 2, -1, 1, 0, 2], "erg g^-1 Myr^-1")
    calc = CGMProfile([0, 2, 4], temperature_cuts=[1e5, 1e6], cooling_rate_field="loss", thermal_field="heat")
    with np.errstate(divide="raise", invalid="raise"):
        data = calc(gas)
    np.testing.assert_allclose(data["cooling_time"].in_units("Myr"), [[300, np.nan, np.nan], [np.nan, np.nan, 100]])
    np.testing.assert_allclose(data["cooling_mass_fraction"], [[0.75, np.nan, np.nan], [np.nan, 0, 1]])


def test_filtered_dynamic_edges_and_physical_units_survive_recipe_and_store(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    particles["mass"].units = "Msol h^-1"
    particles.gas["rho"].units = "Msol kpc^-3 a^-3 h^2"
    particles.gas["width"] = SimArray([4000.0, 0, 0, 0, 0, 0], "pc")
    calc = CGMProfile([0, ParamSum("width"), "8 kpc"], temperature_cuts=["1e5 K"]).filter(FamilyFilter("gas"))
    replay = CalculatorBase.from_key(calc.signature_key)
    assert replay.signature_key == calc.signature_key
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = replay.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    data = hit.value
    np.testing.assert_allclose(data["radial_edges"].in_units("kpc"), [0, 4, 8])
    np.testing.assert_allclose(data["temperature_cuts"].in_units("K"), [1e5])
    np.testing.assert_allclose(data["volume"].in_units("kpc^3"), [[24, 0], [0, 72]])
    np.testing.assert_allclose(data["mass"].in_units("Msol"), [[16, 0], [0, 28]])
    assert np.isnan(data["entropy"][1, 1])


def test_empty_selection_and_zero_mass_have_no_weighted_means(particles):
    gas = particles.gas
    calc = CGMProfile(SimArray([0.0, 2000.0], "pc"), temperature_cuts=SimArray([100.0], "1000 K"))
    with pytest.warns(UserWarning, match="no particles"):
        empty = calc(gas[:0])
    gas["mass"][:] = 0
    for data in (empty, calc(gas)):
        for key in ("mass", "volume", "emission_measure"):
            np.testing.assert_array_equal(data[key], [[0, 0]])
        for key in ("mass_fraction", "volume_fraction", "temperature", "entropy"):
            assert np.isnan(data[key]).all()


def test_mixed_view_and_unavailable_fields_are_rejected_without_derivation(particles, monkeypatch):
    with pytest.raises(ValueError, match="gas"):
        CGMProfile([0, 2])(particles)
    del particles.gas["temp"]
    monkeypatch.setattr(particles, "_derive_array", lambda *args: pytest.fail("unexpected derivation"))
    with pytest.raises(KeyError, match="temp"):
        CGMProfile([0, 2])(particles.gas)
    assert not particles.lazy_derive_off


@pytest.mark.parametrize("field,bad", [("ne", -1), ("nH", np.nan), ("temp", np.inf), ("rho", 0), ("mass", -1)])
def test_invalid_values_cannot_disappear_outside_the_measured_shell(particles, field, bad):
    particles.gas[field][-1] = bad
    with pytest.raises(ValueError):
        CGMProfile([0, 2])(particles.gas)


def test_dimensionless_abundance_and_volumetric_loss_are_not_number_density_or_specific_rate(particles):
    gas = particles.gas
    gas["abundance"] = SimArray(np.ones(len(gas)), "1")
    gas["volume_loss"] = SimArray(np.ones(len(gas)), "erg cm^-3 s^-1")
    gas["u"] = SimArray(np.ones(len(gas)), "km^2 s^-2")
    with pytest.raises(units.UnitsException):
        CGMProfile([0, 2], electron_field="abundance")(gas)
    with pytest.raises(units.UnitsException):
        CGMProfile([0, 2], cooling_rate_field="volume_loss")(gas)


@pytest.mark.parametrize(
    "options",
    [
        {"cooling_time_field": "t", "cooling_rate_field": "loss"},
        {"electron_field": ""},
        {"temperature_cuts": [1e5, 1e5]},
        {"temperature_cuts": [0]},
        {"temperature_cuts": [np.nan]},
    ],
)
def test_invalid_parameters(particles, options):
    with pytest.raises(ValueError):
        CGMProfile([0, 2], **options)(particles.gas)


def test_gadget_phase_sums_with_supplied_number_densities(subfind):
    # Use the stored mass, density and temperature. The two number densities
    # are controlled inputs to the measurement, independent of any gas model.
    family = subfind.gas
    family["test_ne"] = SimArray(np.full(len(family), 1e-2), "cm^-3")
    family["test_nh"] = SimArray(np.full(len(family), 1e-3), "cm^-3")
    gas = family[np.arange(1, 1024, 2)]
    radius = np.asarray(gas["r"].in_units("kpc"))
    temperature = np.asarray(gas["temp"].in_units("K"), dtype=float)
    mass = np.asarray(gas["mass"].in_units("Msol"), dtype=float)
    volume = mass / np.asarray(gas["rho"].in_units("Msol kpc^-3"), dtype=float)
    edges = np.percentile(radius, [10, 50, 90])
    cut = np.median(temperature)
    result = CGMProfile(
        SimArray(edges, "kpc"), temperature_cuts=[cut], electron_field="test_ne", hydrogen_field="test_nh"
    )(gas)
    for row, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        shell = (radius >= start) & (radius < stop)
        for column, phase in enumerate((temperature < cut, temperature >= cut)):
            keep = shell & phase
            assert keep.any()
            cell = row, column
            assert float(result["mass"][cell]) == pytest.approx(mass[keep].sum())
            assert float(result["volume"][cell]) == pytest.approx(volume[keep].sum())
            expected_em = 1e-5 * volume[keep].sum() * units.kpc.in_units("cm") ** 3
            assert float(result["emission_measure"][cell]) == pytest.approx(expected_em)
            assert float(result["temperature"][cell]) == pytest.approx(
                np.average(temperature[keep], weights=mass[keep])
            )
