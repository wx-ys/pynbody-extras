"""Free-fall times and conditional cooling-time statistics."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties.equilibrium import HaloEquilibrium
from pynbodyext.properties.freefall import FreeFallProfile

G = units.G.in_units("kpc^3 Msol^-1 Gyr^-2")


@pytest.fixture
def halo():
    s = pynbody.new(gas=4, dm=2)
    s["mass"].units, s["pos"].units = "Msol h^-1", "kpc a h^-1"
    s.properties.update(a=0.5, h=0.5)
    s["x"][:] = [2, 1, 2, 3, 0, 2]
    s["mass"][:] = [3, 1, 1, 5, 10, 2]
    s.gas["tcool"] = SimArray([2000, 500, 1000, 3000], "Myr")
    return s


@pytest.mark.parametrize("boundary", ["strict", "inclusive"])
def test_all_gravitating_components_and_radius_ties(halo, boundary):
    recipe = FreeFallProfile(boundary=boundary, cooling_time_field="tcool")
    with np.errstate(invalid="raise", divide="raise"):
        out = CalculatorBase.from_key(recipe.signature_key)(halo)
    r = np.abs(np.asarray(halo["x"]))
    mass = np.asarray(halo["mass"]) * 2
    enclosed = np.array([mass[r < x if boundary == "strict" else r <= x].sum() for x in r])
    np.testing.assert_allclose(out["enclosed_mass"].in_units("Msol"), enclosed)
    density = enclosed[r > 0] / (4 * np.pi / 3 * r[r > 0] ** 3)
    times = np.sqrt(3 * np.pi / (32 * G * density))
    np.testing.assert_allclose(out["free_fall_time"].in_units("Gyr")[r > 0], times, rtol=2e-15)
    assert np.isnan(out["free_fall_time"][4])
    np.testing.assert_allclose(out["cooling_to_free_fall"][:4], [2, 0.5, 1, 3] / times[:4])
    assert np.isnan(out["cooling_to_free_fall"][4:]).all()


def test_shell_cooling_compared_with_midpoint_and_particle_means(halo):
    gas = halo.gas
    gas["rho"] = SimArray(np.ones(4), "Msol kpc^-3")
    gas["u"] = SimArray([4, 1, 3, 1], "km^2 s^-2")
    gas["loss"] = SimArray([2, 2, -1, 0], "km^2 s^-2 Gyr^-1")
    edges = [0, "3000 pc", 4, 5]
    calc = FreeFallProfile(edges, definition="local", cooling_rate_field="loss")
    with np.errstate(invalid="raise", divide="raise"):
        out = CalculatorBase.from_key(calc.signature_key)(halo)
    ref = HaloEquilibrium(edges, cosmic_baryon_fraction=0.2, cooling_rate_field="loss")(halo)
    for key in ["free_fall_time", "cooling_time", "cooling_to_free_fall", "cooling_mass_fraction"]:
        np.testing.assert_allclose(out[key], ref[key])
    t1, t2 = np.sqrt(2 * np.array([1, 8]) / (G * np.array([20, 22])))
    np.testing.assert_allclose(out["mean_cooling_to_free_fall"], [(0.5 / t1 + 6 / t2) / 4, np.nan, np.nan])
    np.testing.assert_allclose(out["ratio_of_means"], [6.5 / (t1 + 3 * t2), np.nan, np.nan])
    assert out["mean_cooling_to_free_fall"][0] != pytest.approx(out["ratio_of_means"][0])


def test_only_gas_cools_and_invalid_options(halo):
    assert np.isnan(FreeFallProfile(cooling_time_field="missing")(halo.dm)["cooling_time"]).all()
    assert np.isnan(FreeFallProfile()(halo.gas)["free_fall_time"][1])
    for opts in ({"boundary": "x"}, {"definition": "x"}, {"cooling_time_field": "x", "cooling_rate_field": "y"}):
        with pytest.raises(ValueError):
            FreeFallProfile(**opts)
    with pytest.raises(ValueError):
        FreeFallProfile([1, 1])(halo)


def test_gadget_particle_apertures(subfind):
    halo = subfind.halos()[0]
    result = FreeFallProfile()(halo)
    r = np.linalg.norm(np.asarray(halo["pos"], float), axis=1)
    mass = np.asarray(halo["mass"], float) * halo["mass"].units.ratio("Msol", **halo.conversion_context())
    for i in np.linspace(0, len(halo) - 1, 12, dtype=int):
        assert float(result["enclosed_mass"][i]) == pytest.approx(mass[r < r[i]].sum(), rel=2e-12)
