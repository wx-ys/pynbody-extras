"""Thermal and turbulent Jeans scales and resolution diagnostics."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import tipsy

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties.jeans import JeansAnalysis, jeans_scales

G = units.G.in_units("kpc km^2 s^-2 Msol^-1")


def test_jeans_scales_analytic_limits_and_units():
    rho = SimArray([1.0, 4.0, 1.0], "Msol pc^-3")
    cs = SimArray([1000.0, 1000.0, 2000.0], "m s^-1")
    result = jeans_scales(rho, cs)
    length = np.sqrt(np.pi / (G * 1.0e9))
    mass = 4 * np.pi / 3 * (length / 2) ** 3 * 1.0e9
    np.testing.assert_allclose(result["jeans_length"].in_units("kpc"), length * np.array([1.0, 0.5, 2.0]))
    np.testing.assert_allclose(result["jeans_mass"].in_units("Msol"), mass * np.array([1.0, 0.5, 8.0]))
    assert result["effective_sound_speed"].units == units.Unit("km s^-1")
    np.testing.assert_allclose(jeans_scales(1.0e9, 1.0)["jeans_mass"], mass)
    np.testing.assert_allclose(jeans_scales(rho, 0.0)["jeans_mass"], 0)


@pytest.fixture
def gas():
    sim = pynbody.new(gas=4)
    sim.properties.update(a=0.5, h=0.25)
    sim["pos"].units = "kpc a h^-1"
    sim["x"][:] = [0, 1, 2, 3]
    sim["mass"] = SimArray([1.0, 2.0, 3.0, 4.0], "Msol h^-1")
    sim["rho"] = SimArray([1.0, 1.0, 1.0, 1.0], "Msol kpc^-3 h^2 a^-3")
    sim["cs"] = SimArray(np.array([1.0, 1.0, 2.0, 4.0]) * np.sqrt(0.5 * G / np.pi), "km s^-1")
    sim["smooth"] = SimArray([500.0, 250.0, 500.0, 500.0], "pc")
    sim["kernel_mass"] = SimArray([0.1, 1.0, 0.1, 0.1], "Msol")
    sim["sigma3"] = np.sqrt(3.0) * sim["cs"]
    return sim


def test_jeans_bins_exact_membership_weighted_means_and_resolution(gas):
    bins = Bin1D("r", edges=[0, 2, 3, 4, 5])
    node = JeansAnalysis(bins, resolution_length="750 pc", resolution_mass="0.5 Msol", min_length_ratio=1.5)
    calc = CalculatorBase.from_key(node.signature_key)
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(calc(gas)))
    assert out["assumptions"]["length_source"] == "fixed"
    assert out["assumptions"]["min_length_ratio"] == 1.5
    np.testing.assert_allclose(out["jeans_length"], [1, 1, 2, 4])
    np.testing.assert_allclose(out["mass_ratio"], np.array([1.0, 1.0, 8.0, 64.0]) * np.pi / 6)
    np.testing.assert_array_equal(out["resolved"], [False, False, True, True])
    np.testing.assert_allclose(out["unresolved_mass_fraction"], 0.3)
    profile = out["profile"]
    np.testing.assert_allclose(profile["r_max"], [4, 6, 8, 10])
    np.testing.assert_array_equal(profile["count"], [2, 1, 1, 0])
    np.testing.assert_allclose(profile["mass"], [12, 12, 16, 0])
    np.testing.assert_allclose(profile["unresolved_mass_fraction"], [1, 0, 0, np.nan])
    np.testing.assert_allclose(profile["jeans_length"], [1, 2, 4, np.nan])


def test_thermal_and_turbulent_scales_match_format_fields_with_matching_definitions():
    sim = pynbody.new(gas=3)
    sim["rho"] = SimArray([1e5, 2e7, 3e6], "Msol kpc^-3")
    sim["mass"] = SimArray([1.0, 2.0, 3.0], "Msol")
    sim["c_s"] = SimArray([2.0, 3.0, 4.0], "km s^-1")
    sim["v_disp"] = SimArray([0.0, 2.0, 10.0], "km s^-1")
    sim["c_s_turb"] = tipsy.c_s_turb(sim)
    thermal = JeansAnalysis(sound_speed_field="c_s", sound_speed_model="effective EOS")(sim)
    turbulent = JeansAnalysis(sound_speed_field="c_s", dispersion_field="v_disp")(sim)
    assert thermal["assumptions"]["sound_speed_model"] == "effective EOS"
    assert turbulent["assumptions"]["dispersion_field"] == "v_disp"
    np.testing.assert_allclose(thermal["jeans_mass"], tipsy.mjeans(sim))
    np.testing.assert_allclose(thermal["jeans_length"], tipsy.ljeans(sim))
    np.testing.assert_allclose(turbulent["jeans_mass"], tipsy.mjeans_turb(sim))
    np.testing.assert_allclose(turbulent["jeans_length"], tipsy.ljeans_turb(sim))


def test_default_and_explicit_resolution_sources_and_turbulent_support(gas):
    default = JeansAnalysis()(gas)
    np.testing.assert_allclose(default["resolution_length"], np.cbrt([8, 16, 24, 32]))
    np.testing.assert_allclose(default["resolution_mass"], [4, 8, 12, 16])
    out = JeansAnalysis(length_field="smooth", length_factor=2, mass_field="kernel_mass", dispersion_field="sigma3")(
        gas
    )
    np.testing.assert_allclose(out["effective_sound_speed"], np.sqrt(2) * gas["cs"])
    np.testing.assert_allclose(out["resolution_length"], [1, 0.5, 1, 1])
    np.testing.assert_allclose(out["resolution_mass"], [0.1, 1, 0.1, 0.1])
    np.testing.assert_array_equal(out["resolved"], [True, False, True, True])
    np.testing.assert_allclose(out["unresolved_mass_fraction"], 0.2)


def test_resolution_cut_is_inclusive_and_targets_only_populated_shells(gas):
    measure = JeansAnalysis(Bin1D("rxy", edges=[0, 2.5, 3]), resolution_length=1, min_mass_ratio=0)
    out = measure(gas)
    np.testing.assert_array_equal(out["resolved"], [True, True, True, True])
    np.testing.assert_allclose(out["profile"]["jeans_length"], [1.5, 4])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_length_ratio": -1},
        {"min_mass_ratio": np.inf},
        {"resolution_mass": "0 Msol"},
        {"resolution_length": 0},
        {"resolution_mass": 5, "mass_field": "kernel_mass"},
        {"resolution_length": 0.1, "length_field": "smooth"},
        {"length_factor": True},
        {"length_factor": 2.0},
        {"sound_speed_field": " "},
        {"sound_speed_model": " "},
    ],
)
def test_invalid_resolution(gas, kwargs):
    with pytest.raises(ValueError):
        JeansAnalysis(**kwargs)(gas)


def test_bad_input_and_wrong_bin_geometry(gas):
    with pytest.raises(ValueError):
        JeansAnalysis(Bin1D("x", edges=[0, 1]))(gas)
    with pytest.raises(ValueError, match="gas"):
        JeansAnalysis()(pynbody.new(dm=1))
    with pytest.raises(ValueError):
        JeansAnalysis(Bin1D("r", edges=[0, 1]).filter(FamilyFilter("gas")))(gas)
    with pytest.raises(units.UnitsException):
        jeans_scales(gas["rho"], SimArray(1.0, "yr"))
    for bad in [0.0, -1.0, np.inf, np.nan, np.ma.array([1.0], mask=True)]:
        with pytest.raises(ValueError):
            jeans_scales(bad, 1.0)
    with pytest.raises(ValueError):
        jeans_scales(1.0, 1.0, dispersion=-1.0)
    with pytest.raises(ValueError):
        jeans_scales(1.0, -1.0)


def test_default_resolution_needs_positive_mass_and_empty_input_is_defined(gas):
    gas["mass"][1] = 0
    with pytest.raises(ValueError):
        JeansAnalysis()(gas)
    with pytest.warns(UserWarning, match="no particles"):
        out = JeansAnalysis()(gas[:0])
    assert len(out["jeans_mass"]) == 0
    assert np.isnan(out["unresolved_mass_fraction"])
