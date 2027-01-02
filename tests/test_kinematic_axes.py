"""Centred spatial axes at the resolution limit of a projected velocity map."""

from fractions import Fraction

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase
from pynbodyext.properties import ProjectedKinematics, combine_kinematics
from pynbodyext.util import deps


@pytest.fixture(params=["native", "numpy"])
def backend(request, monkeypatch):
    if request.param == "native":
        require_native()
    else:
        original = deps._native_symbol
        monkeypatch.setattr(
            deps,
            "_native_symbol",
            lambda name, default=None: None if name == "kinematic_apertures" else original(name, default),
        )


def square(weights, offset=0.0):
    stars = pynbody.new(star=4)
    xyz = np.array([[-1.0, -1.0, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 0]])
    xyz[:, :2] += offset
    stars["pos"] = SimArray(xyz, "kpc")
    stars["vel"].units = "km s^-1"
    stars["vz"][:] = [0, 0, 1, 1]
    stars["mass"] = SimArray(weights, "Msol")
    edges = np.array([-2.0, 0, 2]) + offset
    return stars, Bin1D("x", edges=edges) @ Bin1D("y", edges=edges)


@pytest.mark.parametrize("peak", [1.0, 1 + 3e-12, 1 + 4e-12, np.nextafter(1 + 4e-12, np.inf), 1 + 5e-12])
def test_axis_decision_uses_the_stored_weight(backend, peak):
    stars, plane = square([1.0, 1.0, 1.0, peak])
    # For one bright corner the relative eigenvalue split is δ / (4 + 2δ).
    delta = Fraction(float(stars["mass"][-1])) - 1
    resolved = delta / (4 + 2 * delta) > Fraction(1, 10**12)
    expected = 45 if resolved else np.nan
    a = ProjectedKinematics(plane, apertures=[1.0, 1.5])(stars)["apertures"]
    np.testing.assert_allclose(a["photometric_pa_deg"], [np.nan, expected], rtol=0, atol=1e-11)
    np.testing.assert_allclose(a["misalignment_deg"], [np.nan, expected], rtol=0, atol=1e-11)
    np.testing.assert_array_equal(a["covered_area"], [0, 16])
    np.testing.assert_allclose(a["lambda_r"], [np.nan, 1])
    angle = a["kinematic_pa_deg"][1]
    assert min(angle, 180 - angle) < 1e-11


@pytest.mark.parametrize("offset", [0.0, 2.0**36])
def test_equality_has_no_axis_even_on_a_translated_grid(backend, offset):
    # Opposite pairs N+1 and N-1 give a relative split of exactly 1/N.
    n = 10**12
    stars, plane = square([n + 1, n - 1, n - 1, n + 1], offset)
    a = ProjectedKinematics(plane)(stars)["apertures"]
    assert np.isnan(a["photometric_pa_deg"][0])
    assert np.isnan(a["misalignment_deg"][0])
    assert np.isfinite(a["kinematic_pa_deg"][0])


def test_reflection_and_undefined_velocity_survive_recipe_replay(backend):
    stars, plane = square(np.array([1.0, 1.0, 1 + 5e-12, 1.0]) * 2.0**40)
    stars["vz"][:] = 3
    plan = plane.kinematics(apertures=[1.5, 2])
    raw = ProjectedKinematics(plane, apertures=[1.5, 2])(stars)
    for result in (raw, CalculatorBase.from_key(plan.signature_key)(stars), combine_kinematics(raw, psf=[[1]])):
        a = result["apertures"]
        np.testing.assert_allclose(a["photometric_pa_deg"], [135, 135], rtol=0, atol=1e-11)
        assert np.isnan(a["kinematic_pa_deg"]).all()
        assert np.isnan(a["misalignment_deg"]).all()


def test_nested_shells_use_only_the_selected_flux(backend):
    stars = pynbody.new(star=7)
    stars["pos"] = SimArray([[0, 0, 0], [-1, -1, 0], [-1, 1, 0], [1, -1, 0], [1, 1, 0], [-2, 0, 0], [2, 0, 0]], "kpc")
    stars["mass"] = SimArray([1.0, 1.0, 1.0, 1.0, 1.0, 2e-12, 2e-12], "Msol")
    stars["vel"].units = "km s^-1"
    plane = Bin1D("x", -2.5, 2.5, 5) @ Bin1D("y", -2.5, 2.5, 5)
    a = ProjectedKinematics(plane, apertures=[0.5, 1.5, 2.0])(stars)["apertures"]
    np.testing.assert_array_equal(a["covered_area"], [1, 5, 7])
    np.testing.assert_allclose(a["photometric_pa_deg"], [np.nan, np.nan, 0], rtol=0, atol=1e-11)
