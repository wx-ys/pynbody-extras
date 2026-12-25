"""Independent affine and degenerate limits of local force and vorticity budgets."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.turbulence import FieldGradients, LocalGasDynamics, Turbulence

P = "Msol km^2 s^-2 kpc^-3"
G = "km^2 s^-2 kpc^-1"


@pytest.fixture
def gas():
    s = pynbody.new(gas=27)
    xyz = np.indices((3, 3, 3)).reshape(3, -1).T.astype(float) - 1
    s.properties.update(a=0.25, h=0.5)
    s["pos"] = SimArray(2000 * xyz, "pc a h^-1")
    s["rho"] = SimArray(2 + xyz[:, 0], "Msol kpc^-3")
    s["pressure"] = SimArray(10 + 3 * xyz[:, 1], P)
    s["vel"] = SimArray(xyz @ np.array([[1, 2, 0], [-2, 0, 0], [0, 0, 3]]) + 7, "km s^-1")
    s["grav"] = SimArray([0, 3, 0] / (2 + xyz[:, 0:1]), G)
    return s


def test_orthogonal_gradients_and_exact_force_balance(gas):
    result = LocalGasDynamics(acceleration_field="grav")(gas)
    rho = np.asarray(gas["rho"])
    np.testing.assert_allclose(result["baroclinic"][:, 2], 3 / rho**2, atol=1.0e-12)
    np.testing.assert_allclose(result["baroclinic"][:, :2], 0, atol=1.0e-12)
    np.testing.assert_allclose(result["hse_residual"].in_units(P + " kpc^-1"), 0, atol=1e-12)
    assert result["support_valid"].all()
    np.testing.assert_allclose(result["hse_error"], 0, atol=1e-12)
    np.testing.assert_allclose(result["enstrophy"], 8)
    np.testing.assert_allclose(result["compression"][:, 2], -16)
    np.testing.assert_allclose(result["stretching"][:, 2], 12)
    np.testing.assert_allclose(result["vorticity_source"].in_units("km^2 s^-2 kpc^-2")[:, 2], 3 / rho**2 - 4)
    np.testing.assert_allclose(result["enstrophy_source"], 4 * (3 / rho**2 - 4))
    gas["grav"] *= 2
    other = LocalGasDynamics(acceleration_field="grav")(gas)
    np.testing.assert_allclose(other["hse_error"], 0.5)
    np.testing.assert_allclose(other["hse_residual"][:, 1], -3)


def test_weak_gravity_cut_keeps_the_absolute_residual(gas):
    gas["grav"][:2] = [[0, 1e-10, 0], [0, 0, 0]]
    node = LocalGasDynamics(acceleration_field="grav", min_acceleration="1e-6 km^2 s^-2 kpc^-1")
    data = CalculatorBase.from_key(node.signature_key)(gas)
    assert not data["support_valid"][:2].any() and data["support_valid"][2:].all()
    assert np.isnan(data["hse_error"][:2]).all()
    np.testing.assert_allclose(data["hse_residual"][:2, 1], 3)
    with pytest.raises(ValueError):
        LocalGasDynamics(acceleration_field="grav", min_acceleration=-1)(gas)


def test_negative_potential_gradient_and_rigid_rotation(gas):
    xyz = np.asarray(gas["pos"].in_units("kpc"))
    gas["phi"] = SimArray(-2 * xyz[:, 1], "km^2 s^-2")
    gas["pressure"] = SimArray(10 + 4 * xyz[:, 1], P)
    gas["rho"][:] = 2
    gas["vel"][:] = np.cross([0, 0, 2], xyz)
    data = LocalGasDynamics(potential_field="phi")(gas)
    np.testing.assert_allclose(data["gravity"][:, 1], 2)
    np.testing.assert_allclose(data["hse_error"], 0, atol=1e-12)
    np.testing.assert_allclose(data["vorticity_source"], 0, atol=1e-12)
    gas["phi"][:] = 0
    data = LocalGasDynamics(potential_field="phi")(gas)
    assert data["gradient_valid"].all() and not data["support_valid"].any()
    assert np.isnan(data["hse_error"]).all()


def test_parallel_gradients_and_shared_fits_are_replayable(gas, monkeypatch):
    import pynbodyext.extensions.properties.turbulence as module

    gas["pressure"][:] = np.asarray(gas["rho"]) * 5.0
    names = {"rho": "Msol kpc^-3", "pressure": P, "vel": "m s^-1"}
    recipe = Pipeline({"grad": FieldGradients(names), "local": LocalGasDynamics()})
    names.clear()
    monkeypatch.setattr(module, "_BATCH", 30)
    codec = ValueCodec(portable_only=True)
    value = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(gas)))
    data = value["local"]
    assert "hse_error" not in data
    np.testing.assert_allclose(data["baroclinic"], 0, atol=1.0e-12)
    reference = Turbulence(sound_speed_field=None)(gas)
    for key in reference:
        np.testing.assert_allclose(data[key], reference[key], atol=1.0e-12)
    np.testing.assert_allclose(value["grad"]["rho"], data["density_gradient"], atol=1.0e-12)
    np.testing.assert_allclose(value["grad"]["vel"].in_units("km s^-1 kpc^-1"), data["velocity_gradient"], atol=1.0e-12)


def test_periodicity_and_singular_fits(gas):
    gas["pos"][0, 0] += 20000
    data = LocalGasDynamics(box_size="10 kpc")(gas)
    np.testing.assert_allclose(data["density_gradient"][:, 0], 1)
    gas["z"][:] = 0
    data = LocalGasDynamics(acceleration_field="grav")(gas)
    for key in ("hse_error", "baroclinic", "compression", "stretching"):
        assert np.isnan(data[key]).all()
    assert not data["gradient_valid"].any()
    assert not data["support_valid"].any()


def test_malformed_or_unavailable_fields_fail_before_measurement(gas):
    with pytest.raises(ValueError, match="one|both"):
        LocalGasDynamics(acceleration_field="grav", potential_field="phi")
    with pytest.raises(ValueError):
        FieldGradients({})
    with pytest.raises(ValueError):
        LocalGasDynamics(neighbours=2)
    with pytest.raises(ValueError, match="gas"):
        LocalGasDynamics()(pynbody.new(star=4))
    with pytest.raises(units.UnitsException):
        LocalGasDynamics(acceleration_field="vel")(gas)
    gas["rho"][0] = 0
    with pytest.raises(ValueError, match="positive"):
        LocalGasDynamics()(gas)
