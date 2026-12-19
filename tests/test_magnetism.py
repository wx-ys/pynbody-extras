"""Field normalization, vanishing fields and electron-weighted ray diagnostics."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.magnetism import MagneticDiagnostics
from pynbodyext.properties.sightlines import Sightline


@pytest.fixture
def gas():
    sim = pynbody.new(gas=2)
    sim["pos"].units, sim["vel"].units, sim["mass"].units = "pc", "m s^-1", "Msol"
    sim["mass"][:] = [1, 2]
    sim["vel"][:] = [[3000, 4000, 0], [500, 0, 0]]
    sim["rho"] = SimArray([2.0, 3.0], "1e-24 g cm^-3")
    sim["p"] = SimArray([4.0, 1.2], "1e-12 erg cm^-3")
    sim["B"] = np.array([[0.0, 3.0, 4.0], [0, 0, 0]])
    return sim


def test_magnetic_units_replay_and_zero_field(gas):
    calc = MagneticDiagnostics(magnetic_unit="uG")
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(gas)))
    pressure = (5e-6) ** 2 / (8 * np.pi)
    speed = 5e-6 / np.sqrt(4 * np.pi * 2e-24) / 1e5
    np.testing.assert_allclose(data["magnetic_pressure"].in_units("erg cm^-3"), [pressure, 0], atol=0)
    np.testing.assert_allclose(data["alfven_speed"].in_units("km s^-1"), [speed, 0])
    np.testing.assert_allclose(data["alfven_mach"], [5 / speed, np.nan])
    np.testing.assert_allclose(data["plasma_beta"], [4e-12 / pressure, np.nan])
    gas["B"].units = "1e-6 g^1/2 cm^-1/2 s^-1"
    other = MagneticDiagnostics()(gas)
    np.testing.assert_allclose(other["alfven_speed"], data["alfven_speed"])
    with pytest.raises(ValueError, match="unit"):
        calc(gas)


def test_magnetic_field_explicit_scale_or_native_units_required(gas):
    with pytest.raises(ValueError, match="unit"):
        MagneticDiagnostics()(gas)
    with pytest.raises(ValueError, match="unit"):
        MagneticDiagnostics(magnetic_unit="field")(gas)
    gas["B"].units = "K"
    with pytest.raises(units.UnitsException):
        MagneticDiagnostics()(gas)


def test_magnetic_tesla_conversion_and_invalid_vector(gas):
    reference = MagneticDiagnostics(magnetic_unit="uG")(gas)
    gas["B"][:] *= 1e-10
    result = MagneticDiagnostics(magnetic_unit="T")(gas)
    np.testing.assert_allclose(result["alfven_speed"], reference["alfven_speed"])
    gas["B"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        MagneticDiagnostics(magnetic_unit="T")(gas)


def test_electron_column_and_directed_faraday_rotation(gas):
    gas["smooth"] = SimArray([1, 1], "pc")
    gas["ne"] = SimArray([2, 3], "cm^-3")
    gas["rho"][:] = [1, 2]
    gas["rho"].units = "Msol pc^-3"
    a, b = [0, 0, -1], [0, 0, 1]
    params = {"electron_field": "ne", "magnetic_field": "B", "magnetic_unit": "uG"}
    forward = Sightline(a, b, **params)(gas)
    reverse = Sightline(b, a, **params)(gas)
    length = 1.5 / np.pi
    assert float(forward["dispersion_measure"].in_units("pc cm^-3")) == pytest.approx(5 * length)
    assert float(forward["rotation_measure"].in_units("rad m^-2")) == pytest.approx(0.812 * 8 * length)
    assert float(reverse["rotation_measure"]) == pytest.approx(-float(forward["rotation_measure"]))
    assert float(Sightline(a, b, electron_field="ne")(gas)["dispersion_measure"]) == pytest.approx(5 * length)
