"""Transport in half-open spherical shells and disjoint temperature phases."""

from itertools import pairwise

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import Unit, UnitsException

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store import InMemoryResultStore
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParamSum, RadialMassFlux, RadialTransport
from pynbodyext.transforms import ShiftVelTo


@pytest.fixture
def particles():
    sim = pynbody.new(gas=7, dm=1)
    sim["pos"].units = "kpc"
    sim["vel"].units = "kpc Gyr^-1"
    sim["mass"].units = "Msol"
    gas = sim.gas
    gas["pos"][:] = [[0, 0, 0], [1, 0, 0], [0, -2, 0], [3, 0, 0], [0, 0, -4], [5, 0, 0], [9, 0, 0]]
    gas["vel"][:] = [[99, 0, 0], [3, 4, 0], [0, 4, 0], [0, 99, 0], [0, 0, -2], [-2, 0, 0], [99, 0, 0]]
    gas["mass"][:] = [100, 2, 3, 9, 6, 1, 100]
    gas["temp"] = SimArray([1e4, 1e4, 1e5, 1e6, 1e6, 1e4, 1e5], "K")
    gas["Z"] = np.array([0, 0.1, 0.2, 0.5, 0.5, 0.1, 0])
    gas["metal_mass"] = SimArray([0, 0.2, 0.6, 4.5, 3, 0.1, 0], "Msol").in_units("kg")
    sim.dm["pos"][:] = [1, 0, 0]
    sim.dm["vel"][:] = [10, 0, 0]
    sim.dm["mass"][:] = 10
    return sim


def test_signed_phase_budget_uses_full_kinetic_energy_and_radial_crossing_speed(particles):
    calc = RadialTransport([0, 3, 6, 9], temperature_cuts=[1e5, 1e6], metal_fraction_field="Z")
    with np.errstate(divide="raise", invalid="raise"):
        data = calc.filter(FamilyFilter("gas"))(particles)
    np.testing.assert_array_equal(data["radial_edges"].in_units("kpc"), [0, 3, 6, 9])
    np.testing.assert_array_equal(data["temperature_cuts"].in_units("K"), [1e5, 1e6])
    assert data["mass_flux"].units == data["metal_mass_flux"].units == Unit("Msol yr^-1")
    assert data["kinetic_energy_flux"].units == Unit("erg s^-1")
    np.testing.assert_allclose(data["mass_flux"].in_units("Msol Gyr^-1"), [[2, -4, 0], [-2 / 3, 0, 4], [0, 0, 0]])
    np.testing.assert_allclose(
        data["metal_mass_flux"].in_units("Msol Gyr^-1"), [[0.2, -0.8, 0], [-0.2 / 3, 0, 2], [0, 0, 0]]
    )
    # Speed (3, 4, 0) transports 25/2 per unit mass. Purely tangential motion transfers nothing.
    energy = data["kinetic_energy_flux"].in_units("Msol kpc^2 Gyr^-3")
    np.testing.assert_allclose(energy, [[25, -32, 0], [-4 / 3, 0, 8], [0, 0, 0]])


@pytest.mark.parametrize("vmin", [0, "3 kpc Gyr^-1"])
def test_phase_and_direction_sums_match_single_shells_on_repeated_indexed_rows(particles, vmin):
    gas = particles.gas[[4, 1, 1, 2, 5, 6]]
    edges = [0, 2, 6, 9]
    profiles = {}
    for direction in ("inflow", "outflow", "net"):
        options = {"direction": direction, "vmin": vmin}
        data = RadialTransport(edges, temperature_cuts=[1e5], metal_mass_field="metal_mass", **options)(gas)
        profiles[direction] = data
        other = RadialTransport(edges, temperature_cuts=[1e5], metal_fraction_field="Z", **options)(gas)
        np.testing.assert_allclose(data["metal_mass_flux"], other["metal_mass_flux"])
        for key, field in (("mass_flux", "mass"), ("metal_mass_flux", "metal_mass")):
            expected = [float(RadialMassFlux(a, b, mass_field=field, **options)(gas)) for a, b in pairwise(edges)]
            np.testing.assert_allclose(data[key].sum(axis=1), expected, atol=1e-22)
    for key in ("mass_flux", "kinetic_energy_flux", "metal_mass_flux"):
        np.testing.assert_allclose(profiles["net"][key], profiles["inflow"][key] + profiles["outflow"][key])


def test_unphased_uses_only_positions_velocities_and_mass_and_restores_frame(particles):
    before = particles["vel"].copy()
    calc = RadialTransport([0, 3], temperature_field="not_present")
    shifted = calc.transform(ShiftVelTo(np.array([3.0, 0.0, 0.0])))
    result = Pipeline({"shifted": shifted, "original": calc})(particles.dm)
    assert set(result["original"]) == {"radial_edges", "temperature_cuts", "mass_flux", "kinetic_energy_flux"}
    assert result["original"]["temperature_cuts"].shape == (0,)
    for name, speed in (("shifted", 7), ("original", 10)):
        np.testing.assert_allclose(result[name]["mass_flux"].in_units("Msol Gyr^-1"), [[10 * speed / 3]])
    np.testing.assert_array_equal(particles["vel"], before)


def test_physical_edges_and_rates_survive_replay_and_storage(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["pos"].units = "kpc a h^-1"
    particles["mass"].units = "Msol h^-1"
    particles.gas["dr"] = SimArray([6000.0, 0, 0, 0, 0, 0, 0], "pc")
    calc = RadialTransport(
        [0, ParamSum("dr"), "12 kpc"], temperature_cuts=["100000 K"], metal_fraction_field="Z"
    ).filter(FamilyFilter("gas"))
    replay = CalculatorBase.from_key(calc.signature_key)
    store = InMemoryResultStore()
    first = calc.run(particles, store=store)
    hit = replay.run(particles, store=store)
    assert hit.from_store and hit.store_ref == first.store_ref
    data = hit.value
    np.testing.assert_allclose(data["radial_edges"].in_units("kpc"), [0, 6, 12])
    np.testing.assert_allclose(data["mass_flux"].in_units("Msol Gyr^-1"), [[4, -8], [-4 / 3, 8]])
    np.testing.assert_allclose(data["metal_mass_flux"].in_units("Msol Gyr^-1"), [[0.4, -1.6], [-0.4 / 3, 4]])
    np.testing.assert_allclose(data["kinetic_energy_flux"].in_units("Msol kpc^2 Gyr^-3"), [[50, -64], [-8 / 3, 16]])


def test_empty_selection_and_temperature_units(particles):
    calc = RadialTransport(SimArray([0.0, 3000.0, 6000.0], "pc"), temperature_cuts=SimArray([100.0], "1000 K"))
    restored = CalculatorBase.from_key(calc.signature_key)
    assert restored.signature_key == calc.signature_key
    with pytest.warns(UserWarning, match="no particles"):
        empty = calc(particles.gas[:0])
    np.testing.assert_array_equal(empty["mass_flux"], np.zeros((2, 2)))
    data = restored(particles.gas)
    np.testing.assert_allclose(data["temperature_cuts"].in_units("K"), [1e5])
    np.testing.assert_allclose(data["mass_flux"].in_units("Msol Gyr^-1"), [[2, -4], [-2 / 3, 4]])


def test_missing_temperature_does_not_trigger_an_ionization_model(particles, monkeypatch):
    gas = particles.gas
    del gas["temp"]
    gas["u"] = SimArray(np.ones(len(gas)), "km^2 s^-2")
    monkeypatch.setattr(particles, "_derive_array", lambda *args: pytest.fail("unexpected field derivation"))
    calc = RadialTransport([0, 3], temperature_cuts=[1e5])
    with pytest.raises(KeyError, match="temp"):
        calc(gas)
    assert not gas.lazy_derive_off


@pytest.mark.parametrize("edges", [[], [1], [-1, 2], [3, 2], [1, 1], [0, np.inf], [np.nan, 1], [[0, 1]]])
def test_invalid_radial_edges(particles, edges):
    with pytest.raises(ValueError, match="radial_edges"):
        RadialTransport(edges)(particles.gas)


@pytest.mark.parametrize("cuts", [[0], [-1], [np.inf], [1e5, 1e5], [1e6, 1e5], [[1e5]]])
def test_invalid_temperature_cuts(particles, cuts):
    with pytest.raises(ValueError, match="temperature_cuts"):
        RadialTransport([0, 3], temperature_cuts=cuts)(particles.gas)


@pytest.mark.parametrize(
    "field,value",
    [
        ("Z", -1),
        ("Z", 1.01),
        ("Z", np.nan),
        ("temp", -1),
        ("temp", np.inf),
        ("metal_mass", -1),
        ("mass", np.nan),
        ("vel", np.inf),
    ],
)
def test_bad_data_cannot_disappear_in_a_shell_or_direction_cut(particles, field, value):
    particles.gas[field][-1] = value
    metals = {"metal_mass_field": field} if field == "metal_mass" else {"metal_fraction_field": "Z"}
    with pytest.raises(ValueError):
        RadialTransport([1, 3], temperature_cuts=[1e5], direction="inflow", **metals)(particles.gas)


def test_invalid_field_and_selection_options(particles):
    with pytest.raises(ValueError, match="metal"):
        RadialTransport([0, 1], metal_mass_field="metal_mass", metal_fraction_field="Z")(particles.gas)
    with pytest.raises(ValueError, match="direction"):
        RadialTransport([0, 1], direction="both")(particles.gas)
    with pytest.raises(ValueError, match="vmin"):
        RadialTransport([0, 1], vmin=-1)(particles.gas)
    with pytest.raises(ValueError, match="metal"):
        RadialTransport([0, 1], metal_mass_field="vel")(particles.gas)
    with pytest.raises(UnitsException):
        RadialTransport([0, 1], metal_fraction_field="mass")(particles.gas)
    with pytest.raises(UnitsException):
        RadialTransport([0, 1], metal_mass_field="temp")(particles.gas)


def test_gadget_transport_against_independent_particle_sums(subfind):
    gas = subfind.gas[np.arange(0, 1024, 2)]
    radius = np.asarray(gas["r"].in_units("kpc"))
    vr = np.asarray(gas["vr"].in_units("kpc yr^-1"))
    mass = np.asarray(gas["mass"].in_units("Msol"))
    speed2 = np.sum(np.asarray(gas["vel"].in_units("km s^-1"), dtype=float) ** 2, axis=1)
    edges = np.percentile(radius, [25, 50, 75])
    data = RadialTransport(
        SimArray(edges, "kpc"), direction="outflow", temperature_cuts=[1e5], metal_fraction_field="metals"
    )(gas)
    hot = np.asarray(gas["temp"].in_units("K")) >= 1e5
    metals = np.asarray(gas["metals"], dtype=float)
    energy = data["kinetic_energy_flux"].in_units("Msol km^2 s^-2 yr^-1")
    for row, (a, b) in enumerate(pairwise(edges)):
        keep = (radius >= a) & (radius < b) & (vr > 0)
        assert keep.any()
        for column, phase in enumerate((~hot, hot)):
            chosen = keep & phase
            flux = mass[chosen] * vr[chosen] / (b - a)
            assert float(data["mass_flux"][row, column]) == pytest.approx(np.sum(flux), rel=1e-6)
            assert float(data["metal_mass_flux"][row, column]) == pytest.approx(np.sum(flux * metals[chosen]), rel=1e-6)
            assert float(energy[row, column]) == pytest.approx(0.5 * np.sum(flux * speed2[chosen]), rel=1e-6)
