"""Absorption from velocity components, with a continuum outside the spectrum."""

import math

import numpy as np
import pytest
from pynbody.array import SimArray
from scipy.integrate import quad

from pynbodyext.properties.line_profiles import voigt_spectrum


def test_gaussian_limit_and_integrated_strength_with_a_shifted_component():
    ray = {"velocity": SimArray([-1000, 2000], "m s^-1"), "particle_column": SimArray([2, 4], "1e18 m^-2")}
    v = np.linspace(-30, 30, 1201)
    data = voigt_spectrum(ray, v, integrated_cross_section=1e-14, sigma=[1.0, 2.0])
    expected = (2 * np.exp(-0.5 * (v + 1) ** 2) + 2 * np.exp(-0.125 * (v - 2) ** 2)) / math.sqrt(2 * math.pi)
    np.testing.assert_allclose(data["optical_depth"], expected, rtol=2e-13, atol=1e-30)
    np.testing.assert_allclose(data["flux"], np.exp(-expected), rtol=2e-15)
    assert math.fsum(data["optical_depth"]) * 0.05 == pytest.approx(6, rel=5e-15)


def test_voigt_matches_direct_convolution_at_irregular_samples():
    ray = {"velocity": [4.0], "particle_column": [1e14]}
    v = np.array([-5.0, 2.0, 4.0, 7.0, 12.0])

    def profile(x):
        return quad(
            lambda u: math.exp(-u * u / 2) / math.sqrt(2 * math.pi) * 0.7 / math.pi / ((x - 4 - 2 * u) ** 2 + 0.7**2),
            -12,
            12,
            epsabs=1e-15,
            epsrel=2e-13,
        )[0]

    out = voigt_spectrum(ray, v, integrated_cross_section=1e-14, sigma=2, lorentz_hwhm=0.7)
    np.testing.assert_allclose(out["optical_depth"], [profile(x) for x in v], rtol=2e-13)


def test_instrument_blurs_transmission_after_saturation_and_preserves_weak_deficits():
    v = np.arange(-60.0, 61.0)
    ray = {"velocity": [0.0], "particle_column": [1.0]}
    out = voigt_spectrum(ray, v, integrated_cross_section=400, sigma=3, instrumental_sigma=2)
    assert out["intrinsic_flux"][60] == pytest.approx(math.exp(-400 / 3 / math.sqrt(2 * math.pi)), abs=0, rel=2e-14)
    assert out["flux"][60] > out["intrinsic_flux"][60]
    assert math.fsum(out["depth"]) == pytest.approx(math.fsum(1 - out["intrinsic_flux"]), rel=2e-14)
    weak = voigt_spectrum(ray, v, integrated_cross_section=1e-23, sigma=3, instrumental_sigma=2)
    assert math.fsum(weak["depth"]) == pytest.approx(1e-23, rel=1e-14, abs=0)
    blank = voigt_spectrum({"velocity": [], "particle_column": []}, v, integrated_cross_section=1, sigma=2)
    np.testing.assert_array_equal(blank["flux"], 1)


@pytest.mark.parametrize(
    "options",
    [
        {"velocity": [0, 2, 1]},
        {"sigma": 0},
        {"sigma": [1, 2]},
        {"lorentz_hwhm": -1},
        {"integrated_cross_section": 0},
        {"velocity": [1, 2, 4], "instrumental_sigma": 2},
        {"sightline": {"velocity": [0], "particle_column": [-1]}},
        {"sightline": {"velocity": [0], "particle_column": [1, 1]}},
    ],
)
def test_invalid_components_or_grid(options):
    config = {
        "sightline": {"velocity": [0], "particle_column": [1]},
        "velocity": [-2, 0, 1],
        "integrated_cross_section": 1,
        "sigma": 1,
    }
    with pytest.raises(ValueError):
        voigt_spectrum(**(config | options))
