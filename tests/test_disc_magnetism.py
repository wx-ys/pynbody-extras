"""Cylindrical field geometry and cosmic ray thermodynamics."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray
from scipy.spatial.transform import Rotation

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.magnetism import CosmicRayPressure, DiscMagneticField


@pytest.fixture
def gas():
    s = pynbody.new(gas=5)
    s["pos"] = SimArray(np.array([[1.0, 0, 0], [0, 1, 0], [0, -2, 0], [-3, 0, 0], [0, 0, 2]]) * 1000, "pc")
    s["mass"] = SimArray([1.0, 3, 1, 1, 3], "Msol")
    s["rho"] = SimArray(np.ones(5), "1e-24 g cm^-3")
    s["B"] = np.array([[0.0, 1, 0], [0, 0, 1], [-2, 0, 0], [0, 0, 0], [1, 2, 3]])
    s["ecr"] = SimArray(np.arange(5.0), "km^2 s^-2")
    return s


def test_volume_weighted_reversal_axes_and_replay(gas):
    center = SimArray([0.0, 0, 0], "pc")
    n = np.array([0.0, 0, 2])
    node = DiscMagneticField(n, center, magnetic_unit="uG", radial_edges=[0, "2 kpc", 3000, 4000, 5000])
    pipe = Pipeline({"field": node, "cr": CosmicRayPressure("ecr")})
    n[:] = center[:] = 1
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(pipe.signature_key)(gas)))
    result = data["field"]
    np.testing.assert_allclose(result["azimuthal_field"] * 1e6, [1.0, 0, -2, 0, np.nan])
    np.testing.assert_allclose(result["radial_field"], [0.0, 0, 0, 0, np.nan])
    np.testing.assert_allclose(result["vertical_field"] * 1e6, [0.0, 1, 0, 0, 3])
    np.testing.assert_allclose(result["pitch_angle"], [0, np.nan, 0, np.nan, np.nan], atol=1e-15)
    assert result["toroidal_fraction"] == pytest.approx(5 / 8)
    assert result["poloidal_fraction"] == pytest.approx(3 / 8)
    profile = result["profile"]
    np.testing.assert_allclose(profile["radial_edges"], [0, 2, 3, 4, 5])
    np.testing.assert_allclose(profile["mean_azimuthal_field"] * 1e6, [0.25, -2, 0, np.nan])
    np.testing.assert_array_equal(profile["reversal"], [True, False, False])
    np.testing.assert_allclose(profile["poloidal_fraction"], [0.75, 0, np.nan, np.nan])
    np.testing.assert_allclose(data["cr"]["pressure"].in_units("erg cm^-3"), np.arange(5) * 1e-14 / 3)
    assert data["cr"]["gamma"] == pytest.approx(4 / 3)
    np.testing.assert_allclose(CosmicRayPressure("ecr", gamma=1.5)(gas)["pressure"], data["cr"]["energy_density"] * 0.5)


def test_smooth_pitch_convention_rotation_and_center(gas):
    gas["B"][0] = [1, 1, 0]
    gas["B"][2] = [-2, 2, 0]
    ref = DiscMagneticField([0, 0, 1], [0, 0, 0], magnetic_unit="uG")(gas)
    np.testing.assert_allclose(ref["pitch_angle"].in_units("deg")[[0, 2]], [45, 45])
    rot = Rotation.from_rotvec([0.2, 0.9, -1.2])
    center = np.array([3.0, -1, 1])
    gas["pos"][:] = rot.apply(np.asarray(gas["pos"])) + 1000 * center
    gas["B"][:] = rot.apply(gas["B"])
    out = DiscMagneticField(rot.apply([0.0, 0, 1]), center, magnetic_unit="uG")(gas)
    for key in ("radial_field", "azimuthal_field", "vertical_field", "pitch_angle", "toroidal_fraction"):
        np.testing.assert_allclose(out[key], ref[key], atol=1e-14)


@pytest.mark.parametrize("field,toroidal", [([0.0, 0, 1], 0.0), ([0.0, 1, 0], 1.0)])
def test_single_vertical_or_azimuthal(gas, field, toroidal):
    gas["B"][0] = field
    data = DiscMagneticField([0, 0, 1], [0, 0, 0], magnetic_unit="G")(gas[:1])
    assert data["toroidal_fraction"] == pytest.approx(toroidal)
    assert data["poloidal_fraction"] == pytest.approx(1 - toroidal)


def test_all_axis_and_zero_energy_have_undefined_fractions(gas):
    for s in (gas[-1:], gas[3:4]):
        data = DiscMagneticField([0, 0, 1], [0, 0, 0], magnetic_unit="G")(s)
        assert np.isnan(data["toroidal_fraction"])


def test_rotated_vertical_field_does_not_imply_reversals(gas):
    rot = Rotation.from_rotvec([0.2, 0.9, -1.2])
    normal = rot.apply([0.0, 0, 1])
    gas["pos"][:] = rot.apply(gas["pos"])
    gas["B"][:] = normal
    out = DiscMagneticField(normal, [0, 0, 0], magnetic_unit="G", radial_edges=[0, 1500, 2500, 3500])(gas)
    assert not out["profile"]["reversal"].any()
    assert np.isnan(out["pitch_angle"]).all()
    np.testing.assert_array_equal(out["profile"]["mean_azimuthal_field"], 0)


def test_single_precision_vertical_field_and_axial_positions():
    rot = Rotation.from_rotvec([0.2, 0.9, -1.2])
    normal = rot.apply([0.0, 0, 1])
    s = pynbody.new(gas=5)
    xyz = [[0.5, 0, 0], [-1.5, 0, 0], [2.5, 0, 0], [-3.5, 0, 0], [0, 0, 1]]
    # Replace the default double-precision position buffer.
    del s["pos"]
    s["pos"] = SimArray(rot.apply(xyz).astype("f4"), "kpc")
    assert s["pos"].dtype == np.float32
    s["mass"] = SimArray(np.ones(5), "Msol")
    s["rho"] = SimArray(np.ones(5), "Msol kpc^-3")
    s["B"] = np.tile(normal.astype("f4"), (5, 1))
    out = DiscMagneticField(normal, [0, 0, 0], magnetic_unit="G", radial_edges=[0, 1, 2, 3, 4])(s)
    assert not out["profile"]["reversal"].any()
    assert np.isnan(out["pitch_angle"]).all()
    assert not out["axis_valid"][-1]


def test_magnetic_validation(gas):
    with pytest.raises(ValueError):
        DiscMagneticField([0, 0, 0], [0, 0, 0])(gas)
    with pytest.raises(ValueError):
        DiscMagneticField([0, 0, 1], [0, 0, 0], magnetic_unit="G", radial_edges=[0, 0])(gas)
    with pytest.raises(ValueError):
        CosmicRayPressure("ecr", gamma=1)(gas)
    gas["ecr"][:] = -1
    with pytest.raises(ValueError):
        CosmicRayPressure("ecr")(gas)
    with pytest.raises(units.UnitsException):
        CosmicRayPressure("rho")(gas)
