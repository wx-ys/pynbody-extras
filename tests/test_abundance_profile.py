"""Element masses, integrated abundance ratios, gradients and transport."""

import math

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import AbundanceProfile, RadialTransport
from pynbodyext.transforms import ShiftVelTo


@pytest.fixture
def particles():
    sim = pynbody.new(gas=5, star=1)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "kpc", "kpc Gyr^-1", "Msol"
    gas = sim.gas
    gas["x"][:] = [0.5, 0.5, 1, 2, 3]
    gas["vx"][:] = [1, -2, 1, 2, 3]
    gas["mass"][:] = [1, 2, 3, 4, 5]
    gas["O"] = np.array([0.01, 0.02, 0, 0.04, 0.01])
    gas["H"] = np.array([0.5, 0.25, 0.6, 0, 0.75])
    gas["sfr"] = SimArray([3, 1, 1, 0, 2], "Msol yr^-1")
    return sim


def test_ratio_of_weighted_totals_and_element_transport_replay(particles):
    edges = [0, 1, 2, 3, 4, 5]
    bins = Bin1D("r", edges=edges, include_rightmost=False)
    calc = Pipeline(
        {
            "weighted": AbundanceProfile("O", "H", bins=bins, weight_field="sfr"),
            "mass": AbundanceProfile("O", "H", bins=bins),
            "transport": RadialTransport(edges, metal_fraction_field="O"),
        }
    ).filter(FamilyFilter("gas"))
    replay = CalculatorBase.from_key(calc.signature_key)
    codec = ValueCodec(portable_only=True)
    with np.errstate(invalid="raise", divide="raise"):
        out = codec.decode(codec.encode(replay(particles)))
    weighted = out["weighted"]
    mass = out["mass"]
    np.testing.assert_array_equal(mass["count"], [2, 1, 1, 1, 0])
    np.testing.assert_allclose(mass["numerator_mass"].in_units("Msol"), [0.05, 0, 4 * 0.04, 0.05, 0])
    np.testing.assert_array_equal(mass["numerator_mass"], weighted["numerator_mass"])
    np.testing.assert_allclose(mass["denominator_mass"], [1, 1.8, 0, 3.75, 0])
    np.testing.assert_allclose(weighted["weight"].in_units("Msol Gyr^-1"), np.array([4, 1, 0, 2, 0]) * 1e9)
    np.testing.assert_allclose(mass["number_ratio"], np.array([0.05, 0, np.nan, 0.01 / 0.75, np.nan]) * 1.008 / 15.999)
    np.testing.assert_allclose(weighted["number_ratio"][0], (0.05 / 1.75) * 1.008 / 15.999)
    assert np.isnan(mass["log_abundance"][[1, 2, 4]]).all()
    np.testing.assert_allclose(
        out["transport"]["metal_mass_flux"][:, 0].in_units("Msol Gyr^-1"), [-0.07, 0, 4 * 0.04 * 2, 0.15, 0]
    )


def test_enrichment_contributions_use_actual_element_mass_and_allow_untracked_sources(particles):
    particles.properties["h"] = 0.5
    particles["mass"].units = "Msol h^-1"
    gas = particles.gas
    gas["O_II"] = np.array([0.005, 0.002, 0, 0.02, 0.01])
    gas["O_Ia"] = np.array([0.005, 0.010, 0, 0, 0])
    fields = ("O_II", "O_Ia")
    bins = Bin1D("r", edges=[0, 1, 2, 3, 4, 5])
    recipe = AbundanceProfile("O", "H", bins=bins, weight_field="sfr", source_fields=fields)
    codec = ValueCodec(portable_only=True)
    with np.errstate(invalid="raise", divide="raise"):
        out = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(gas)))
    assert out["profile_definition"]["source_fields"] == fields
    np.testing.assert_allclose(out["source_mass"]["O_II"].in_units("Msol"), [0.018, 0, 0.16, 0.1, 0])
    np.testing.assert_allclose(out["source_mass"]["O_Ia"].in_units("Msol"), [0.05, 0, 0, 0, 0])
    np.testing.assert_allclose(out["source_fraction"]["O_II"], [0.18, np.nan, 0.5, 1, np.nan])
    np.testing.assert_allclose(out["source_fraction"]["O_Ia"], [0.5, np.nan, 0, 0, np.nan])
    integrated = AbundanceProfile("O", "H", source_fields=fields)(gas)
    assert float(integrated["source_mass"]["O_II"]) == pytest.approx(0.278)
    assert integrated["source_mass"]["O_II"].units == integrated["numerator_mass"].units
    assert integrated["source_fraction"]["O_Ia"] == pytest.approx(0.05 / 0.52)
    assert "source_mass" not in AbundanceProfile("O", "H")(gas)


def test_enrichment_checks_individual_particles_at_input_precision(particles):
    gas = particles.gas
    gas["O_II"] = np.array([0.006, 0, 0, 0, 0], dtype=np.float32)
    gas["O_Ia"] = np.array([0.004, 0, 0, 0, 0], dtype=np.float32)
    recipe = AbundanceProfile("O", "H", source_fields=("O_II", "O_Ia"))
    assert recipe(gas)["source_fraction"]["O_II"] == pytest.approx(0.006 / 0.26)
    # A local excess must fail even if the total is well below the oxygen budget.
    gas["O_Ia"][0] = 0.00401
    with pytest.raises(ValueError, match="exceed"):
        recipe(gas)
    gas["O_Ia"][0] = 0
    gas["O_Ia"][2] = 1e-20
    with pytest.raises(ValueError, match="exceed"):
        recipe(gas)
    with pytest.raises(UnitsException):
        AbundanceProfile("O", "H", source_fields=("sfr",))(gas)


@pytest.mark.parametrize("fields", ["O_II", ("O_II", "O_II"), ("",), ("O",), ("H",), (3,)])
def test_invalid_enrichment_fields(fields):
    with pytest.raises(ValueError, match="source_fields"):
        AbundanceProfile("O", "H", source_fields=fields)


def test_solar_number_ratio_and_indexed_integrated_inputs(particles):
    particles.properties.update(a=0.5, h=0.25)
    particles["mass"].units = "Msol h^-1"
    solar = 4.90e-4
    gas = particles.gas
    gas["O"][:] = gas["H"] * solar * (15.999 / 1.008)
    out = AbundanceProfile("O", "H", solar_ratio=solar)(gas[[0, 0, 1]])
    assert out["count"] == 3
    assert float(out["denominator_mass"]) == pytest.approx(6)
    assert out["number_ratio"] == pytest.approx(solar)
    assert out["relative_abundance"] == pytest.approx(0, abs=1e-14)
    assert out["log_abundance"] == pytest.approx(12 + np.log10(solar), abs=1e-14)


def test_gradient_of_nonmonotonic_log_profile_and_radial_fit_range(particles):
    gas = particles.gas
    gas["pos"].units = "pc"
    gas["x"][:] = [500, 500, 1500, 2500, 3500]
    gas["Mg"] = np.array([1, 1, 4, 3, 2.0]) * 1e-3
    gas["Fe"] = np.full(5, 0.01)
    log_ratio = np.log10(np.array([0.1, 0.4, 0.3, 0.2]) * 55.845 / 24.305)
    bins = Bin1D("rxy", edges=[0, 1000, 2000, 3000, 4000])
    for limit, last in [(None, 4), ((0.5, 2.5), 3), ((2, 3), 1)]:
        recipe = AbundanceProfile("Mg", "Fe", bins=bins, solar_ratio=1.0, fit_range_kpc=limit)
        out = CalculatorBase.from_key(recipe.signature_key)(gas)
        np.testing.assert_allclose(out["relative_abundance"], log_ratio)
        np.testing.assert_allclose(out["r_max"].in_units("kpc"), [1, 2, 3, 4])
        assert out["fit_count"] == last
        if last > 1:
            slope = np.polyfit(np.arange(last) + 0.5, log_ratio[:last], 1)[0]
            assert out["gradient_dex_per_kpc"] == pytest.approx(slope, abs=1e-14)
        else:
            assert np.isnan(out["gradient_dex_per_kpc"])


def test_custom_field_names_and_missing_values(particles):
    gas = particles.gas
    gas["iron"] = gas["O"].copy()
    calc = AbundanceProfile("iron", "H", atomic_masses=(56, 1))
    assert calc(gas)["number_ratio"] == pytest.approx((0.05 + 4 * 0.04 + 0.05) / (56 * 6.55))
    with pytest.warns(UserWarning, match="no particles"):
        out = calc(gas[:0])
    assert out["count"] == 0 and np.isnan(out["number_ratio"])
    with pytest.raises(KeyError):
        AbundanceProfile("Mg", "H")(gas)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"solar_ratio": 0},
        {"solar_ratio": np.nan},
        {"solar_ratio": True},
        {"atomic_masses": (0, 1)},
        {"atomic_masses": (1,)},
        {"atomic_masses": (1, np.inf)},
        {"weight_field": ""},
        {"fit_range_kpc": (1, 2)},
    ],
)
def test_invalid_recipe(kwargs):
    with pytest.raises(ValueError):
        AbundanceProfile("Fe", "H", **kwargs)


def test_abundance_frame_and_input_validation(particles):
    gas = particles.gas
    with pytest.raises(ValueError, match="bins"):
        AbundanceProfile("O", "H", bins=Bin1D("x", edges=[0, 1]))(gas)
    shift = ShiftVelTo(np.array([1.0, 0, 0]))
    with pytest.raises(ValueError, match="bins"):
        AbundanceProfile("O", "H", bins=Bin1D("r", edges=[0, 1]).transform(shift))
    with pytest.raises(UnitsException):
        AbundanceProfile("mass", "H", atomic_masses=(1, 1))(gas)
    for wrong in [1.01, np.nan, -0.1]:
        gas["O"][-1] = wrong
        with pytest.raises(ValueError):
            AbundanceProfile("O", "H", bins=Bin1D("r", edges=[0, 1]))(gas)


def test_small_contributions_to_element_budget_and_unitless_weights():
    sim = pynbody.new(gas=4097)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["mass"][:] = 1
    sim["mass"][0] = 1e16
    sim["H"] = np.full(len(sim), 0.5)
    sim["O"] = np.full(len(sim), 0.125)
    sim["selection"] = np.ones(len(sim))
    for bins in (None, Bin1D("r", edges=[0, 1, 2])):
        out = AbundanceProfile("O", "H", bins=bins, weight_field="selection")(sim)
        expected = math.fsum(sim["mass"]) / 8
        assert np.ravel(out["numerator_mass"])[0] == pytest.approx(expected, rel=2e-15)
        assert np.ravel(out["weight"])[0] == len(sim)


def test_gadget_oxygen_budget_and_number_ratio(subfind):
    gas = subfind.halos()[0].gas
    mass = np.asarray(gas["mass"], float) * gas["mass"].units.ratio("Msol", **gas.conversion_context())
    oxygen = math.fsum(mass * np.asarray(gas["O"], float))
    hydrogen = math.fsum(mass * np.asarray(gas["H"], float))
    out = AbundanceProfile("O", "H")(gas)
    assert float(out["numerator_mass"]) == pytest.approx(oxygen, rel=2e-13)
    assert float(out["denominator_mass"]) == pytest.approx(hydrogen, rel=2e-13)
    assert out["number_ratio"] == pytest.approx((oxygen / 15.999) / (hydrogen / 1.008), rel=2e-13)

def test_element_defaults_are_read_only_and_overrides_stay_local(particles):
    from pynbodyext.kernels.abundance import ATOMIC_MASSES

    with pytest.raises(TypeError):
        ATOMIC_MASSES["O"] = 16.0
    gas = particles.gas
    original = AbundanceProfile("O", "H")(gas)["number_ratio"]
    custom = AbundanceProfile("O", "H", atomic_masses=(16.0, 1.0))(gas)["number_ratio"]
    assert original == pytest.approx(custom * 16.0 * 1.008 / 15.999)
    assert AbundanceProfile("O", "H")(gas)["number_ratio"] == original
