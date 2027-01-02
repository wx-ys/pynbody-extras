"""Independent physical controls for abundance and black hole feedback decisions."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.properties import AbundanceProfile, BlackHoleAccretion, ChemicalEvolution, black_hole_accretion


def gas():
    sim = pynbody.new(gas=2)
    sim["mass"] = SimArray([1.0, 1.0], "Msol")
    sim["pos"].units = "kpc"
    sim["x"][:] = [0.5, 1.5]
    for name, values in {"H": [0.7, 0.7], "Fe": [0.0007, 0.001], "O": [0.001, 0.008], "Z": [0.002, 0.010]}.items():
        sim[name] = SimArray(values, "1")
    return sim


@pytest.mark.parametrize("mask", [[True, False], [False, True]])
@pytest.mark.parametrize("entry", ["integrated", "radial", "query"])
def test_missing_atomic_calibration_does_not_give_a_zero_abundance(mask, entry):
    values = np.ma.array([55.845, 1.008], mask=mask)
    bins = Bin1D("r", edges=[0, 2])
    with pytest.raises(ValueError, match="mask"):
        if entry == "query":
            key = bins.queries.abundance("Fe", "H", atomic_masses=values).number_ratio
            bins.gas[key](gas())
        else:
            AbundanceProfile("Fe", "H", atomic_masses=values, bins=None if entry == "integrated" else bins)(gas())


def test_visible_wrapped_masses_match_the_number_ratio_on_replay():
    pair = np.ma.array([55.845, 1.008], mask=False)
    plan = AbundanceProfile("Fe", "H", atomic_masses=pair)
    for node in (plan, CalculatorBase.from_key(plan.signature_key)):
        assert node(gas())["number_ratio"] == pytest.approx((0.0007 + 0.001) / 1.4 * 1.008 / 55.845)


@pytest.mark.parametrize("field,first,match", [("Z", 0.001, "Fe"), ("Z", 0.4, "H"), ("H", 1.0, "H")])
def test_mass_constraints_are_checked_per_particle_even_if_the_bin_passes(field, first, match):
    sim = gas()
    sim[field][0] = first
    if first == 0.001:
        assert sim["Fe"].sum() + sim["O"].sum() < sim["Z"].sum()
    plan = ChemicalEvolution([0, 2], family="gas", metallicity_field="Z")
    with pytest.raises(ValueError, match=match):
        CalculatorBase.from_key(plan.signature_key)(sim)


def test_sum_of_measured_elements_is_bounded_even_without_total_metals():
    sim = gas()
    sim["H"][0] = 0.999
    with pytest.raises(ValueError, match="H"):
        ChemicalEvolution([0, 2], family="gas")(sim)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_element_rounding_at_closure_and_unreported_metals_are_allowed(dtype):
    sim = gas()
    for key, values in {"H": [0.9, 0.70], "Fe": [0.03, 0.01], "O": [0.07, 0.01], "Z": [0.1, 0.04]}.items():
        del sim[key]
        sim[key] = SimArray(np.array(values, dtype=dtype), "1")
    plan = ChemicalEvolution([0, 2], family="gas", metallicity_field="Z")
    result = plan(sim)
    np.testing.assert_allclose(result["metal_mass"], [0.14])
    sim["O"][0] += 0.00001
    with pytest.raises(ValueError, match="Fe"):
        plan(sim)


def test_average_of_logs_and_ratio_of_totals_remain_different_estimators():
    sim = gas()
    sim["Fe"][:] = [0.001, 0.01]
    solar = 0.001 / 0.7
    stars = ChemicalEvolution([0, 2], family="gas", solar_fe_h=solar)(sim)
    summed = AbundanceProfile("Fe", "H", solar_ratio=solar * 1.008 / 55.845)(sim)
    assert float(stars["fe_h"][0]) == pytest.approx(0.5)
    assert float(summed["relative_abundance"]) == pytest.approx(np.log10(5.5))


BASE = {"radiative_efficiency": 0.1, "coupling": 0.05}
MODE = {"transition": (0.1, 1e8, 0.0, 1.0), "low_efficiency": 0.2}


@pytest.mark.parametrize("unit", ["Msol yr^-1", "kg s^-1", "Msol Gyr^-1"])
@pytest.mark.parametrize("bondi", [False, True])
def test_switch_at_the_inclusive_threshold_is_stable_and_auditable(unit, bondi):
    masses = SimArray(np.full(5, 1e8), "Msol")
    mdot_edd = black_hole_accretion(masses, np.zeros(5), **BASE)["eddington_rate"]
    ratios = np.array([0.09, 0.1 - 1e-12, 0.1, 0.1 + 1e-12, 0.11])
    selector = (mdot_edd * ratios).in_units(unit)
    actual = mdot_edd * 0.02 if bondi else selector
    sim = pynbody.new(dm=5)
    sim["M"], sim["rate"], sim["supply"] = masses, actual, selector
    model = BlackHoleAccretion("M", "rate", bondi_field="supply" if bondi else None, **BASE, **MODE)
    direct = black_hole_accretion(masses, actual, bondi_rate=selector if bondi else None, **BASE, **MODE)
    reference = black_hole_accretion(masses, actual, **BASE)["bolometric_luminosity"]
    for data in (direct, CalculatorBase.from_key(model.signature_key)(sim)):
        np.testing.assert_array_equal(data["high_state"], [False, False, True, True, True])
        np.testing.assert_array_equal(data["at_transition"], [False, False, True, False, False])
        np.testing.assert_allclose(data["selection_ratio"], ratios)
        np.testing.assert_allclose(data["threshold"], 0.1)
        np.testing.assert_allclose(
            data["feedback_power"], reference * np.array([2.0, 2.0, 0.05, 0.05, 0.05]), rtol=2e-14
        )


def test_single_precision_rate_selects_the_same_state_in_the_live_view():
    masses = SimArray(np.full(3, 1.0e8), "Msol")
    edd = black_hole_accretion(masses, np.zeros(3), **BASE)["eddington_rate"]
    rate = (edd * np.array([0.09999, 0.1, 0.10001])).in_units("kg s^-1").astype(np.float32)
    sim = pynbody.new(dm=3)
    sim["M"], sim["supply"] = masses, rate
    live = BlackHoleAccretion("M", "supply", **BASE, **MODE)(sim)
    direct = black_hole_accretion(masses, rate, **BASE, **MODE)
    for result in (direct, live):
        np.testing.assert_array_equal(result["at_transition"], [False, True, False])
        np.testing.assert_array_equal(result["high_state"], [False, True, True])


def test_hidden_solar_reference_is_not_a_valid_calibration():
    hidden = np.ma.array(0.02, mask=True)
    with pytest.raises(ValueError):
        AbundanceProfile("Fe", "H", solar_ratio=hidden)(gas())
    with pytest.raises(ValueError):
        ChemicalEvolution([0, 2], family="gas", solar_fe_h=hidden)(gas())


def test_budget_violation_outside_the_aperture_still_invalidates_the_source():
    sim = gas()
    sim["Z"][1] = 0.002
    with pytest.raises(ValueError, match="Fe"):
        ChemicalEvolution([0, 1], family="gas", metallicity_field="Z")(sim)


def test_unitful_and_bare_accretion_inputs_keep_different_contracts():
    sim = pynbody.new(dm=1)
    sim["M"] = np.array([1.0e8])
    sim["rate"] = SimArray([1.0], "Msol yr^-1")
    with pytest.raises(ValueError, match="units"):
        BlackHoleAccretion("M", "rate", **BASE)(sim)
    assert black_hole_accretion([1.0e8], [1.0], **BASE)["feedback_power"][0] > 0


@pytest.mark.parametrize(
    "override",
    [
        {"hydrogen_field": "Fe"},
        {"oxygen_field": "H"},
        {"iron_field": "O"},
        {"metallicity_field": "Fe"},
        {"metallicity_field": "O"},
        {"metallicity_field": "H"},
    ],
)
def test_element_names_are_distinct_before_building_a_recipe(override):
    with pytest.raises(ValueError, match="distinct"):
        ChemicalEvolution([0, 2], family="gas", **override)


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_transition_requires_finite_scalars_in_kernel_and_measurement(index, invalid):
    transition = list(MODE["transition"])
    transition[index] = invalid
    mode = {**MODE, "transition": tuple(transition)}
    with pytest.raises(ValueError, match="transition.*finite"):
        black_hole_accretion([1.0e8], [1.0], **BASE, **mode)
    sim = pynbody.new(dm=1)
    sim["M"] = SimArray([1.0e8], "Msol")
    sim["rate"] = SimArray([1.0], "Msol yr^-1")
    with pytest.raises(ValueError, match="transition.*finite"):
        BlackHoleAccretion("M", "rate", **BASE, **mode)(sim)
