"""Test band luminosity normalization and foreground dust through the shared renderer."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.imaging.volume import Camera, JointScene, StellarLayer, TransferFunction, VoronoiVolume


def test_population_matches_intrinsic_band_luminosities_and_can_be_rendered():
    from pynbodyext.imaging.volume import population_rgb

    stars = {
        "pos": SimArray([[0, 0, 500], [0, 0, -500]], "pc"),
        "age": SimArray([10, 900], "Myr"),
        "massform": [1e4, 1e4],
        "metals": [0.002, 0.002],
    }
    intrinsic = population_rgb(stars["age"], stars["metals"], stars["massform"])
    layer = StellarLayer.from_population(stars, reference="1e24 erg s^-1 Hz^-1")
    np.testing.assert_allclose(layer.rgb, np.asarray(intrinsic.in_units("erg s^-1 Hz^-1")) / 1e24)
    with pytest.raises(KeyError):
        StellarLayer.from_population({**stars, "mass": [1, 2]}, initial_mass="other", reference=1)
    gas = VoronoiVolume([[0, 0, 0]], dust=SimArray([1], "Msol kpc^-3"))
    cam = Camera([0, 0, 0], [0, 0, 1], 1, 2, 1)
    k = SimArray([0.5, 1, 2], "kpc^2 Msol^-1")
    screen = TransferFunction().dust("dust", kappa=k)
    joint = JointScene(gas, layer).render(cam, screen)
    depth = np.array([[1.5], [0.5]])
    np.testing.assert_allclose(joint.rgb[0, 0], np.sum(layer.rgb * np.exp(-depth * np.asarray(k)), axis=0))
    np.testing.assert_allclose(joint.transmittance, 1)


def test_colored_dust_on_partial_chords_adds_to_grey_gas():
    stars = StellarLayer([[0, 0, -0.5], [0, 0, 1.5]], [[3, 4, 6], [5, 7, 8]])
    cam = Camera([0, 0, 0], [0, 0, 1], 1, 4, 1)
    gas = VoronoiVolume([[0, 0, -1], [0, 0, 1]], rho=SimArray([1, 3], "Msol kpc^-3"), metals=[0.1, 0.2])
    grey = TransferFunction().opacity("rho", reference=1, strength=0.1).constant(color="red")
    k = SimArray([1, 3, 6], "kpc^2 Msol^-1")
    dusty = grey.dust("rho", metallicity_field="metals", dust_to_metals=0.5, kappa=k)
    gas_only = gas.render(cam, grey)
    result = gas.render(cam, dusty, stars=stars)
    tau = np.array([0.15, 0.65])[:, None] + np.array([0.075, 0.55])[:, None] * np.asarray(k)
    np.testing.assert_allclose(result.rgb[0, 0], gas_only.rgb[0, 0] + (stars.rgb * np.exp(-tau)).sum(axis=0))
    np.testing.assert_allclose(result.transmittance, gas_only.transmittance)


def test_cartesian_dust_respects_grid_entry_and_exit():
    gas = VolumeData(axes=("x", "y", "z"), edges=([-1, 1],) * 3, dust=SimArray(np.ones((1, 1, 1)), "Msol kpc^-3"))
    stars = StellarLayer([[0, 0, -2], [0, 0, 0], [0, 0, 2]], np.eye(3))
    cam = Camera([0, 0, 0], [0, 0, 1], 3, 6, 3)
    screen = TransferFunction().dust("dust", kappa=SimArray([1, 2, 3], "kpc^2 Msol^-1"))
    result = gas.render(cam, screen, stars=stars, batch_size=1)
    np.testing.assert_allclose(result.rgb[1, 1], np.exp([0, -2, -6]))
