"""Single-plane weak lensing sign, units, incomplete annuli and physical projection."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import ParticleDeposit
from pynbodyext.properties.lensing import LensingMap, LensingProfile, lensing_geometry, lensing_map, lensing_profile

EDS = {"h": 0.7, "omegaM0": 1.0, "omegaL0": 0.0}
SIGMA = "Msol kpc^-2"


def test_eds_positive_lens_source_distance_and_foreground():
    geo = lensing_geometry(1, 2, cosmology=EDS)
    chi_l, chi_s = 2 * 299792.458 / 70 * (1 - 1 / np.sqrt([2, 3]))
    dls = (chi_s - chi_l) / 3
    assert dls > 0
    np.testing.assert_allclose(geo["lens_source_distance"].in_units("Mpc"), dls)
    expected = (
        299792.458**2 / (4 * np.pi * units.G.in_units("kpc km^2 s^-2 Msol^-1")) * (chi_s / 3) / (chi_l / 2) / dls / 1000
    )
    np.testing.assert_allclose(geo["sigma_crit"].in_units(SIGMA), expected)
    for z in (0, 0.5, 1):
        front = lensing_geometry(1, z, cosmology=EDS)
        assert not front["behind_lens"] and np.isposinf(front["sigma_crit"])
        profile = lensing_profile([0, 1, 2], [1, 2], front["sigma_crit"])
        np.testing.assert_array_equal(profile["tangential_shear"], 0)
        np.testing.assert_array_equal(profile["kappa"], 0)


def test_uniform_sheet_point_mass_and_missing_core():
    r = np.array([0, 1, 2, 4])
    m = np.pi * np.diff(r**2) * 2
    sheet = lensing_profile(r, m, "10 Msol kpc^-2", background=1.0)
    np.testing.assert_allclose(sheet["sigma"], 1)
    np.testing.assert_allclose(sheet["kappa"], 0.1)
    np.testing.assert_allclose(sheet["delta_sigma"], 0, atol=1e-12)
    np.testing.assert_allclose(sheet["tangential_shear"], 0, atol=1e-12)
    missing = lensing_profile(r[1:], m[1:], 1.0)
    assert np.isnan(missing["delta_sigma"]).all()
    assert not missing["inner_known"]
    point = lensing_profile(r[1:], m[1:], 10, inner_mass=2 * np.pi + 100, background=2.0)
    assert point["inner_known"]
    np.testing.assert_allclose(point["delta_sigma"], 100 / (np.pi * r[2:] ** 2))
    np.testing.assert_allclose(point["tangential_shear"], np.asarray(point["delta_sigma"]) / 10)


def test_foreground_replays_and_gaps_are_rejected():
    sim = pynbody.new(star=2)
    sim["pos"] = SimArray([[0.0, 0.0, 1.0], [1.0, 0.0, -2.0]], "kpc")
    sim["mass"] = SimArray([1.0, 2.0], "Msol")
    front = lensing_geometry(1, 0.5, cosmology=EDS)["sigma_crit"]
    bins = Bin1D("rxy", edges=[0.0, 1.0, 2.0])
    xy = Bin1D("x", edges=[-1.0, 1.0, 2.0]) @ Bin1D("y", edges=[-1.0, 1.0])
    recipe = Pipeline({"radial": LensingProfile(bins, front), "map": LensingMap(front, source=ParticleDeposit(xy))})
    out = CalculatorBase.from_key(recipe.signature_key)(sim)
    np.testing.assert_array_equal(out["map"]["kappa"], 0)
    np.testing.assert_array_equal(out["radial"]["tangential_shear"], 0)
    np.testing.assert_allclose(out["radial"]["annular_mass"], [1.0, 2.0])
    with pytest.raises(ValueError):
        LensingProfile(Bin1D("rxy", lows=[0.0, 1.5], highs=[1.0, 2.0]), 1.0)(sim)
    with pytest.raises(ValueError):
        LensingProfile(Bin1D("r", edges=[0.0, 1.0, 2.0]), 1.0)(sim)


@pytest.mark.data
def test_gadget_halo_mass_recovered_from_both_lensing_observables(subfind):
    z = subfind.properties["z"]
    crit = lensing_geometry(z, z + 1, cosmology=subfind)["sigma_crit"]
    subfind.physical_units()
    halo = subfind.halos()[0]
    with pynbody.analysis.halo.center(halo, mode="com", with_velocity=False):
        outer = np.max(np.abs(np.asarray(halo["pos"]))) * 2
        bins = Bin1D("rxy", edges=np.linspace(0, outer, 16))
        xy = Bin1D("x", edges=np.linspace(-outer, outer, 16)) @ Bin1D("y", edges=np.linspace(-outer, outer, 24))
        profile = LensingProfile(bins, crit)(halo)
        image = LensingMap(crit, source=ParticleDeposit(xy))(halo)
        total = np.asarray(halo["mass"].in_units("Msol")).sum(dtype=np.float64)
        recovered = (image["kappa"] * image["cell_measure"] * crit).in_units("Msol").sum()
        np.testing.assert_allclose(recovered, total, rtol=1e-6)
        np.testing.assert_allclose(profile["enclosed_mass"][-1], total, rtol=1e-6)


def test_cartesian_projection_and_annuli_agree_and_replay():
    s = pynbody.new(dm=3)
    s.properties.update(a=0.25, h=0.5)
    s["pos"] = SimArray([[0, 0, 0], [3000, 0, 0], [5000, 0, 1000]], "pc a h^-1")
    s["mass"] = SimArray([1.0, 2.0, 5.0], "Msol h^-1")
    sigma = SimArray(1e-5, "Msol pc^-2")
    xy = Bin1D("x", edges=[-2000, 2000, 6000]) @ Bin1D("y", edges=[-1000, 1000])
    deposit = ParticleDeposit(xy, method="ngp")
    bins = Bin1D("rxy", edges=[2000, 4000, 6000])
    profile = LensingProfile(bins, sigma)
    recipe = Pipeline({"map": LensingMap(sigma, source=deposit), "annuli": profile})
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(s)))
    np.testing.assert_allclose(out["map"]["kappa"], [[0.1], [0.7]])
    np.testing.assert_allclose(lensing_map(deposit(s), sigma, background="1 Msol kpc^-2")["kappa"], [[0], [0.6]])
    radial = out["annuli"]
    assert radial["inner_known"]
    np.testing.assert_allclose(radial["annular_mass"], [4, 10])
    np.testing.assert_allclose(radial["radius"], [2, 3])
    np.testing.assert_allclose(radial["mean_sigma"], [6 / (4 * np.pi), 16 / (9 * np.pi)])
    np.testing.assert_allclose(radial["sigma"], [4 / (3 * np.pi), 10 / (5 * np.pi)])
    np.testing.assert_allclose(radial["delta_sigma"], np.asarray(radial["mean_sigma"]) - np.asarray(radial["sigma"]))


@pytest.mark.parametrize(
    "call",
    [
        lambda: lensing_profile([0, 1], [1], 1.0, inner_mass=1.0),
        lambda: lensing_profile([0, 1], [1], -1.0),
        lambda: lensing_profile([0, 1], [-1], 1.0),
        lambda: lensing_profile([0, 1, 3], [1], 1.0),
        lambda: lensing_geometry(0, 1, cosmology=EDS),
        lambda: lensing_map({"density": SimArray(np.ones(4), SIGMA)}, 1.0),
    ],
)
def test_invalid_lens(call):
    with pytest.raises(ValueError):
        call()
