"""Geometric and SPH normalization checks for finite gas sightlines."""

from math import erf, sqrt

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from pynbody.sph.kernels import CubicSplineKernel
from scipy.integrate import quad

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.sightlines import Sightline


@pytest.fixture
def gas():
    sim = pynbody.new(gas=4)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "pc", "km s^-1", "Msol"
    sim["pos"][:] = [[0, 0, 0], [0, 0, 2], [1.2, 0, -1], [2, 0, 0]]
    sim["vel"][:, 2] = [-2, 1, 3, 4]
    sim["mass"][:] = [1, 2, 1, 3]
    sim["rho"] = SimArray(np.ones(4), "Msol pc^-3")
    sim["smooth"] = SimArray(np.ones(4), "pc")
    sim["n_ion"] = SimArray([2.0, 3.0, 4.0, 5.0], "cm^-3")
    return sim


def test_finite_ray_clips_support_and_replays(gas):
    calc = Sightline([0, 0, "-4 pc"], [0, 0, "2 pc"], "n_ion", velocity_edges=[-3, "0 km s^-1", 2, 4])
    codec = ValueCodec(portable_only=True)
    out = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(gas)))
    spline = CubicSplineKernel()
    # Full central kernel, a half kernel at the endpoint and an offset crossing.
    central = 1.5 / np.pi
    offset = quad(lambda z: spline.get_value(np.hypot(1.2, z)), -1.6, 1.6)[0]
    np.testing.assert_array_equal(out["index"], [2, 0, 1])
    np.testing.assert_allclose(out["distance"].in_units("pc"), [3, 4, 6])
    np.testing.assert_allclose(out["path_length"].in_units("pc"), [offset, central, central], rtol=1e-9)
    np.testing.assert_allclose(out["velocity"], [3, -2, 1])
    expected = units.pc.in_units("cm") * np.array([2 * central, 3 * central, 4 * offset])
    np.testing.assert_allclose(out["velocity_column"].in_units("cm^-2"), expected)
    assert float(out["column_density"]) == pytest.approx(expected.sum())


def test_ray_reversal_and_partial_kernel_outside_end(gas):
    sim = gas[:1]
    a, b, c = (SimArray(np.array([3.0, 0, 4.0]) * f, "pc") for f in (-1, -0.1, 1))
    forward = Sightline(a, b, "n_ion")(sim)
    reverse = Sightline(b, a, "n_ion")(sim)
    rest = Sightline(b, c, "n_ion")(sim)
    full = Sightline(a, c, "n_ion")(sim)
    assert 0 < forward["column_density"] < full["column_density"] / 2
    assert forward["column_density"] + rest["column_density"] == pytest.approx(float(full["column_density"]))
    assert float(forward["column_density"]) == pytest.approx(float(reverse["column_density"]))
    np.testing.assert_allclose(forward["velocity"], [-1.6])
    np.testing.assert_allclose(reverse["velocity"], [1.6])


def test_ray_no_intersection_is_observed_zero(gas):
    result = Sightline([0, 1, 2], [1, 1, 2], "n_ion", velocity_edges=[0, 1])(gas)
    assert not len(result["index"])
    assert float(result["column_density"]) == 0
    np.testing.assert_array_equal(result["velocity_column"], [0])


def test_ray_density_conversion_consistent_with_electron_path(gas):
    calc = Sightline([0, 0, "-1.5 pc"], [0, 0, "1.5 pc"], "n_ion", electron_field="n_ion")
    data = calc(gas)
    expected = data["dispersion_measure"].in_units("cm^-2")
    np.testing.assert_allclose(data["column_density"], expected)
    gas["smooth"][1] = 0
    with pytest.raises(ValueError, match="positive"):
        calc(gas)


def test_no_implicit_species_derivation(gas, monkeypatch):
    monkeypatch.setattr(gas, "_derive_array", lambda *_: pytest.fail("implicit derivation"))
    with pytest.raises(KeyError):
        Sightline([0, 0, -1], [0, 0, 1], "HI")(gas)


def test_element_ion_thermal_velocity_structure(gas):
    sim = gas[:1]
    sim["O"] = np.array([0.1])
    sim["f"] = np.array([0.2])
    sim["temp"] = SimArray([16 * units.m_p.in_units("g") / units.k.in_units("g km^2 s^-2 K^-1")], "K")
    result = Sightline(
        [0, 0, -1],
        [0, 0, 1],
        element_field="O",
        ion_fraction_field="f",
        atomic_mass="16 m_p",
        velocity_edges=[-3, -1],
        thermal_broadening=True,
    )(sim)
    expected = (
        0.02 * units.Msol.in_units("g") / (16 * units.m_p.in_units("g")) * 1.5 / np.pi / units.pc.in_units("cm") ** 2
    )
    assert float(result["column_density"]) == pytest.approx(expected)
    np.testing.assert_allclose(result["velocity_column"], [expected * erf(1 / sqrt(2))])


@pytest.mark.parametrize(
    "end, kwargs",
    [
        ([0, 0, 0], {"number_field": "n_ion"}),
        ([1, 2], {"number_field": "n_ion"}),
        ([1, 2, 3], {"number_field": "n_ion", "element_field": "O"}),
        ([1, 2, 3], {"magnetic_field": "B"}),
        ([1, 2, 3], {"velocity_edges": [0, 1], "electron_field": "n_ion"}),
        ([1, 2, 3], {"number_field": "n_ion", "thermal_broadening": True, "velocity_edges": [0, 1]}),
    ],
)
def test_reject_invalid_sightlines(gas, end, kwargs):
    with pytest.raises(ValueError):
        Sightline([0, 0, 0], end, **kwargs)(gas)
