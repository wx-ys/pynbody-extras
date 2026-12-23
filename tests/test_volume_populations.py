"""SSP template interpolation, absolute luminosity and physical input checks."""

import h5py
import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.analysis import cosmology, luminosity
from pynbody.array import SimArray

from pynbodyext.imaging.volume.populations import population_rgb

# A 0 AB mag source at 10 pc, in erg/s/Hz.
L0 = 4 * np.pi * units.Unit("10 pc").ratio("cm") ** 2 * 3631e-23


def test_custom_table_rgb_order_initial_mass_and_log_interpolation():
    # The SSP table stores [metallicity, age] in log space, per initial Msol.
    mag = np.array([[0.0, 2.0], [3.0, 5.0]])
    table = luminosity.SSPTable([6.0, 8.0], [-4.0, -2.0], {"b": mag + 2, "r": mag, "g": mag + 1}, is_ab_system=True)
    snap = pynbody.new(star=3)
    snap.properties.update(h=0.5)
    snap.s["massform"] = SimArray([1.0, 3.0, 0.0], "Msol h^-1")
    with luminosity.use_custom_ssp_table(table):
        rgb = population_rgb(
            SimArray([10.0, 10.0, 1.0], "Myr"),
            SimArray([0.1, 0.1, 0.01], "0.01"),
            snap.s["massform"],
            bands=("r", "g", "b"),
            bounds="raise",
        )
    expected = np.array([[2.0], [6.0], [0]]) * L0 * 10 ** (-0.4 * np.array([[2.5, 3.5, 4.5]]))
    np.testing.assert_allclose(rgb.in_units("erg s^-1 Hz^-1"), expected, rtol=2e-14)
    np.testing.assert_array_equal(snap.s["massform"], [1, 3, 0])


def test_clamping_is_explicit_and_independent_per_band():
    wide = luminosity.SSPTable(
        [6.0, 9.0], [-4.0, -1.0], {"r": [[0, 3], [3, 6]], "g": [[1, 4], [4, 7]]}, is_ab_system=True
    )
    narrow = luminosity.SSPTable([7.0, 8.0], [-3.0, -2.0], {"i": [[1, 2], [2, 3]]}, is_ab_system=True)
    table = luminosity.MultiSSPTable(narrow, wide)
    age = np.array([0, 1e6, 1e9, 1e10])
    metals = np.array([0, 0.0001, 0.1, 0.8])
    with pytest.warns(UserWarning, match="4.*age.*4.*metal"):
        rgb = population_rgb(age, metals, np.ones(4), table=table)
    expected = L0 * 10 ** (-0.4 * np.array([[1, 0, 1], [1, 0, 1], [3, 6, 7], [3, 6, 7]]))
    np.testing.assert_allclose(rgb, expected, rtol=2e-14)
    np.testing.assert_array_equal(age, [0, 1e6, 1e9, 1e10])
    np.testing.assert_array_equal(metals, [0, 0.0001, 0.1, 0.8])
    with pytest.raises(ValueError, match="age"):
        population_rgb(age, metals, np.ones(4), table=table, bounds="raise")


def test_empty_vectors_and_band_validation():
    assert population_rgb([], [], []).shape == (0, 3)
    for bands in (["i", "g"], ("i", "r", ""), ("i", "r", "unknown"), ("i", None, "g")):
        with pytest.raises(ValueError, match="band"):
            population_rgb([], [], [], bands=bands)
    with pytest.raises(ValueError, match="AB"):
        population_rgb([1e8], [0.001], [1], bands=("I", "R", "B"))
    with pytest.raises(ValueError, match="bounds"):
        population_rgb([], [], [], bounds="guess")


@pytest.mark.parametrize(
    "args",
    [
        ([0, 1], [0.01], [1]),
        ([1], [[0.01]], [1]),
        ([True], [0.01], [1]),
        ([np.nan], [0.01], [1]),
        ([-1], [0], [1]),
        ([1], [-0.1], [1]),
        ([1], [1.5], [1]),
        ([1], [0.01], [np.inf]),
        ([1], [0.01], [-1]),
        ([1], [0.01], np.ma.array([1], mask=[True])),
        (SimArray([1.0], "pc"), [0.01], [1]),
        ([1], SimArray([0.01], "K"), [1]),
        ([1], [0.01], SimArray([1.0], "yr")),
    ],
)
def test_invalid_ssp_arrays(args):
    with pytest.raises(ValueError):
        population_rgb(*args)


def _pynbody_reference(age, metallicity, initial_mass):
    stars = pynbody.new(star=len(age)).s
    stars["age"] = SimArray(age, "yr")
    stars["metals"] = metallicity
    stars["massform"] = SimArray(initial_mass, "Msol")
    # Deliberately different from initial mass.
    stars["mass"] = stars["massform"] * 0.75
    mags = np.column_stack([luminosity.calc_mags(stars, band=b) for b in ("i", "r", "g")])
    return L0 * 10 ** (-0.4 * mags)


@pytest.mark.data
def test_agora_ssp_matches_pynbody_calc_mags(_test_data):
    with h5py.File(_test_data / "arepo" / "agora_100.hdf5") as data:
        h, s = data["Header"].attrs, data["PartType4"]
        seconds = (h["Time"] - s["EMP_StellarFormationTime"][:]) * h["UnitLength_in_cm"] / h["UnitVelocity_in_cm_per_s"]
        age = seconds * units.s.ratio("yr")
        mass = s["EMP_InitialStellarMass"][:] * h["UnitMass_in_g"] * units.g.ratio("Msol")
        metals = s["Metallicity"][:]
    assert len(age) == 15848 and age.min() == 0
    with pytest.warns(UserWarning, match="age"):
        rgb = population_rgb(age, metals, mass)
    np.testing.assert_allclose(rgb, _pynbody_reference(age, metals, mass), rtol=3e-14)


@pytest.mark.data
def test_cosmobox_ssp_in_grid_matches_pynbody_calc_mags(_test_data):
    path = _test_data / "arepo" / "cosmobox_015.hdf5"
    sim = pynbody.load(path)
    with h5py.File(path) as data:
        h, s = data["Header"].attrs, data["PartType4"]
        redshift = 1 / s["EMP_StellarFormationTime"][:] - 1
        mass = s["EMP_InitialStellarMass"][:] * h["UnitMass_in_g"] * units.g.ratio("Msol") / h["HubbleParam"]
        metals = s["Metallicity"][:]
    ages = cosmology.age(sim, unit="yr") - np.asarray(cosmology.age(sim, redshift, unit="yr"))
    selected = (ages >= 3.981e6) & (metals >= 1.6e-4) & (metals <= 0.00947)
    assert selected.sum() == 28
    args = ages[selected], metals[selected], mass[selected]
    rgb = population_rgb(*args, bounds="raise")
    np.testing.assert_allclose(rgb, _pynbody_reference(*args), rtol=3e-14)
