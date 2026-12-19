"""Energy, rate and mode checks with independent SI constants."""

import math

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.accretion import BlackHoleAccretion, black_hole_accretion

# SI reference with the solar mass and Julian year used by the snapshot reader.
C = 299792458.0
MSUN = 1.98842e30
YEAR = 31557600
LEDD = 4 * math.pi * 6.67430e-11 * 1.67262192369e-27 * C * MSUN / 6.6524587321e-29
MEDD = LEDD / (0.1 * C**2) * YEAR / MSUN


def test_si_luminosities_super_eddington_and_rate_conversion():
    m = np.array([1e6, 3e8, 5e9])
    rates = MEDD * m * [0, 0.5, 2.0]
    result = black_hole_accretion(
        SimArray(m / 1e6, "1e6 Msol"), SimArray(rates * MSUN / YEAR, "kg s^-1"), radiative_efficiency=0.1, coupling=0.2
    )
    np.testing.assert_allclose(result["eddington_rate"].in_units("Msol yr^-1"), MEDD * m, rtol=3e-15)
    np.testing.assert_allclose(result["eddington_luminosity"].in_units("W"), LEDD * m, rtol=3e-15)
    np.testing.assert_allclose(result["eddington_ratio"], [0, 0.5, 2.0], rtol=3e-15)
    np.testing.assert_allclose(
        result["bolometric_luminosity"].in_units("W"), rates * MSUN / YEAR * 0.1 * C**2, rtol=3e-15
    )
    np.testing.assert_allclose(result["feedback_power"].in_units("W"), rates * MSUN / YEAR * 0.02 * C**2, rtol=3e-15)
    assert "high_state" not in result


def test_bondi_selects_mode_but_measured_rate_powers_it_and_replays():
    sim = pynbody.new(dm=3)
    sim.properties.update(a=0.5, h=0.7)
    mass = np.array([1e7, 1e8, 1e10])
    sim["subgrid"] = SimArray(mass * 0.7, "Msol h^-1")
    sim["rate"] = SimArray(MEDD * mass * [0.1, 0.001, 0.08], "Msol yr^-1")
    sim["supply"] = SimArray(MEDD * mass * [0, 0.01, 0.09], "Msol yr^-1")
    calc = BlackHoleAccretion(
        "subgrid",
        "rate",
        radiative_efficiency=0.1,
        coupling=0.3,
        bondi_field="supply",
        transition=(0.002, 1e8, 2.0, 0.1),
        low_efficiency=0.2,
    )
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(sim)))
    np.testing.assert_allclose(data["threshold"], [2e-5, 0.002, 0.1], rtol=1e-14)
    np.testing.assert_allclose(data["bondi_ratio"], [0, 0.01, 0.09])
    np.testing.assert_array_equal(data["high_state"], [False, True, False])
    expected = np.asarray(sim["rate"]) * MSUN / YEAR * C**2 * [0.2, 0.03, 0.2]
    np.testing.assert_allclose(data["feedback_power"].in_units("W"), expected, rtol=3e-15)
    again = CalculatorBase.from_key(calc.signature_key)(sim[[2, 2, 0]])
    np.testing.assert_array_equal(again["feedback_power"], data["feedback_power"][[2, 2, 0]])


def test_fixed_threshold_is_inclusive_and_empty_is_valid():
    args = {"radiative_efficiency": 0.1, "coupling": 0.05}
    mdot = black_hole_accretion([1], [0], **args)["eddington_rate"]
    result = black_hole_accretion([1], mdot / 2, **args, transition=(0.5, 1, 0, 1), low_efficiency=0)
    assert result["high_state"][0]
    assert black_hole_accretion([], [], **args)["feedback_power"].size == 0


@pytest.mark.parametrize(
    "case",
    [
        {"mass": [0]},
        {"mass": [np.nan]},
        {"accretion_rate": [-1]},
        {"mass": [1, 1]},
        {"bondi_rate": [-1]},
        {"bondi_rate": []},
        {"mass": SimArray([1], "s")},
        {"coupling": True},
        {"radiative_efficiency": 0},
        {"radiative_efficiency": 1.1},
        {"coupling": np.inf},
        {"low_efficiency": 0.2},
        {"transition": (1, 1, 1, 1)},
        {"transition": (1, 0, 1, 1), "low_efficiency": 0.1},
        {"transition": (1, 1, -1, 1), "low_efficiency": 0.2},
        {"mass": np.ma.array([1], mask=True)},
    ],
)
def test_invalid_physical_inputs(case):
    defaults = {"mass": [1], "accretion_rate": [1], "radiative_efficiency": 0.1, "coupling": 0.1}
    with pytest.raises(ValueError):
        black_hole_accretion(**(defaults | case))
