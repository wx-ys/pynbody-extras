"""Physical RGB extinction coefficients on the existing grey gas transfer path."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.imaging.volume import TransferFunction


def test_direct_dust_preserves_gas_and_converts_extinction_per_kpc():
    kappa = SimArray([0.5, 1.0, 3.0], "cm^2 g^-1")
    tf = TransferFunction().dust("dust_density", kappa=kappa)
    kappa[:] = 0
    fields = {"dust_density": SimArray([1e-22, 0], "g cm^-3")}
    dl = np.array([1.0, 2.0])
    offsets = np.array([0, 2])
    rgb, transmission, valid, grey = tf._integrate(fields, dl, offsets)
    np.testing.assert_array_equal(rgb, 0)
    np.testing.assert_array_equal(transmission, 1)
    np.testing.assert_array_equal(valid, [3])
    np.testing.assert_array_equal(grey, 0)
    # A column through one kpc at 1e-22 g/cm^3 contains about 0.3086 g/cm^2.
    np.testing.assert_allclose(
        tf._stellar_opacity(fields, grey), [[0.154284, 0.308568, 0.925704], [0, 0, 0]], rtol=1e-5
    )


def test_dust_from_metals_can_be_combined_with_other_dust_and_grey_layers():
    kappa = SimArray([0, 1, 3], "kpc^2 Msol^-1")
    original = TransferFunction().dust("gas", kappa=kappa, metallicity_field="Z", dust_to_metals=0.25)
    grey = TransferFunction().opacity("weight", reference=2).constant(color="white")
    tf = original.opacity("weight", reference=2).dust("dust", kappa=kappa).constant(color="white")
    assert original.fields == ("gas", "Z")
    assert tf.fields == ("gas", "Z", "weight", "dust")
    fields = {
        "gas": SimArray([2e-7, 8e-7], "Msol pc^-3"),
        "Z": SimArray([2, 0], "1e-2"),
        "weight": SimArray([0.5, 1], "1"),
        "dust": SimArray([0.5, 2], "Msol kpc^-3"),
    }
    dl, offsets = np.array([0.5, 1]), np.arange(3)
    expected = grey.compose(fields, dl, offsets)
    for plain, dusty in zip(expected, tf.compose(fields, dl, offsets), strict=True):
        np.testing.assert_array_equal(plain, dusty)
    opacity = tf._integrate(fields, dl, offsets)[-1]
    assert grey._stellar_opacity(fields, opacity) is opacity
    np.testing.assert_allclose(tf._stellar_opacity(fields, opacity), [[0.25, 1.75, 4.75], [0.5, 2.5, 6.5]])
    np.testing.assert_array_equal(opacity, [0.25, 0.5])


def test_missing_dust_samples_are_transparent_without_changing_grey_coverage():
    tf = TransferFunction().dust(
        "rho", kappa=SimArray([1, 2, 3], "kpc^2 Msol^-1"), metallicity_field="Z", dust_to_metals=1
    )
    fields = {
        "rho": np.ma.array(SimArray([1, -10, 2, 5, np.inf], "Msol kpc^-3"), mask=[0, 1, 0, 0, 0]),
        "Z": np.array([np.nan, 0.03, 0.0, 0.2, 1]),
    }
    grey = np.ones(5)
    expected = np.ones((5, 3))
    expected[3] += [1, 2, 3]
    np.testing.assert_allclose(tf._stellar_opacity(fields, grey), expected)
    np.testing.assert_array_equal(tf.compose(fields, np.ones(5), np.arange(6))[2], 1)
    with pytest.raises(KeyError, match="Z"):
        tf.compose({"rho": fields["rho"]}, np.ones(5), np.arange(6))


@pytest.mark.parametrize(
    "coefficient",
    [
        [1, 2, 3],
        SimArray([1, 2], "cm^2 g^-1"),
        SimArray([0, 1, 3], "cm^-1"),
        SimArray([1, np.inf, 2], "m^2 kg^-1"),
        SimArray([-1, 2, 3], "cm^2 g^-1"),
        np.ma.array(SimArray([1, 2, 3], "cm^2 g^-1"), mask=[0, 1, 0]),
    ],
)
def test_kappa_requires_three_nonnegative_band_cross_sections_per_dust_mass(coefficient):
    with pytest.raises(ValueError, match="kappa"):
        TransferFunction().dust("rho", kappa=coefficient)


def test_dust_parameters_and_samples_have_physical_ranges():
    kappa = SimArray([1, 2, 3], "kpc^2 Msol^-1")
    for name, fraction in ((None, 1), ("", 0.5), ("Z", None), ("Z", 1.1), ("Z", -0.01), ("Z", True), ("Z", np.nan)):
        with pytest.raises(ValueError):
            TransferFunction().dust("rho", kappa=kappa, metallicity_field=name, dust_to_metals=fraction)
    tf = TransferFunction().dust("rho", kappa=kappa, metallicity_field="Z", dust_to_metals=1.0)
    for rho in (np.array([1]), SimArray([1], "K"), SimArray([-1], "g cm^-3"), SimArray([1e308], "Msol kpc^-3")):
        with pytest.raises(ValueError):
            tf._stellar_opacity({"rho": rho, "Z": np.ones(1)}, np.zeros(1))
    for z in (np.array([-1]), np.array([1.1]), SimArray([1], "Msol")):
        with pytest.raises(ValueError, match="Z"):
            tf._stellar_opacity({"rho": SimArray([1], "g cm^-3"), "Z": z}, np.zeros(1))
