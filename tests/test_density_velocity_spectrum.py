"""Density weights, zero mode and cell geometry of the velocity transform."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray
from pynbody.units import UnitsException

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.fields import ParticleDeposit
from pynbodyext.properties.velocity_spectrum import (
    DensityVelocitySpectrum,
    density_velocity_spectrum,
    velocity_spectrum,
)


@pytest.mark.parametrize("power", [0.5, 1 / 3])
def test_constant_density_reduces_to_volume_modes(power):
    xyz = np.indices((7, 5, 8))
    v = np.zeros((7, 5, 8, 3))
    v[..., 0] = 2 * np.sin(2 * np.pi * xyz[0] / 7) + 10
    v[..., 1] = 4 * np.cos(4 * np.pi * xyz[2] / 8) - 1
    rho = SimArray(np.full(v.shape[:3], 8e-9), "Msol pc^-3")
    out = density_velocity_spectrum(SimArray(v * 1e3, "m s^-1"), rho, 2 * np.pi, [0, 1.5, 2], density_power=power)
    ref = velocity_spectrum(v, 2 * np.pi, [0, 1.5, 2])
    for key in ("energy", "longitudinal_energy", "transverse_energy", "total_energy"):
        np.testing.assert_allclose(out[key], ref[key] * 8 ** (2 * power), atol=1e-24)
    if power == 0.5:
        np.testing.assert_allclose(out["energy"].in_units("Msol km^2 s^-2 kpc^-3"), [8, 32])
    else:
        np.testing.assert_allclose(out["energy"].in_units("Msol^2/3 km^2 s^-2 kpc^-2"), [4, 16])
        with pytest.raises(UnitsException):
            out["energy"].in_units("erg cm^-3")
    np.testing.assert_allclose(out["reference_velocity"], [10, -1, 0], atol=1e-12)
    assert out["mode_count"].tolist() == ref["mode_count"].tolist()


@pytest.mark.parametrize("mean", ["mass", "volume", "none"])
@pytest.mark.parametrize("remove", [True, False])
def test_weighted_parseval_reference_and_zero_mode(mean, remove):
    rng = np.random.default_rng(19)
    rho = rng.uniform(0, 5, (5, 4, 6))
    vel = rng.normal(size=(*rho.shape, 3)) + 11
    old = vel.copy()
    ref = {
        "none": np.zeros(3),
        "mass": np.average(vel.reshape(-1, 3), axis=0, weights=rho.ravel()),
        "volume": vel.mean(axis=(0, 1, 2)),
    }[mean]
    w = np.sqrt(rho)[..., None] * (vel - ref)
    zero = 0.5 * np.sum(w.mean(axis=(0, 1, 2)) ** 2)
    out = density_velocity_spectrum(vel, rho, [2, 3, 4], [0, 1, 4], mean=mean, remove_zero=remove)
    expected = 0.5 * np.mean(np.sum(w**2, axis=-1))
    np.testing.assert_allclose(out["reference_velocity"], ref)
    assert float(out["zero_energy"]) == pytest.approx(zero)
    assert float(out["total_energy"]) == pytest.approx(expected - remove * zero)
    assert float(out["excluded_energy"] + out["energy"].sum() + out["zero_energy"]) == pytest.approx(expected)
    np.testing.assert_array_equal(vel, old)


def test_vacuum_and_invalid_samples():
    vel = np.ones((3, 2, 4, 3))
    rho = np.ones((3, 2, 4))
    vel[0] = np.nan
    with pytest.raises(ValueError):
        density_velocity_spectrum(vel, rho, 2)
    rho[0] = 0
    assert density_velocity_spectrum(vel, rho, 2)["total_energy"] == 0
    with pytest.raises(ValueError):
        density_velocity_spectrum(vel, rho, 2, mean="volume")
    vel[0] = 0
    for bad in [-rho, rho[0], rho * 0, np.ma.array(rho, mask=True), rho + np.inf]:
        with pytest.raises(ValueError):
            density_velocity_spectrum(vel, bad, 2)
    for kwargs in [{"mean": "bad"}, {"remove_zero": 1}, {"density_power": 1}, {"k_edges": [0, 1, 1]}]:
        with pytest.raises(ValueError):
            density_velocity_spectrum(vel, rho, 2, **kwargs)
    with pytest.raises(UnitsException):
        density_velocity_spectrum(vel, SimArray(rho, "K"), 2)


def test_deposition_axis_order_velocity_projection_and_replay():
    xyz = np.indices((4, 2, 3)).reshape(3, -1).T
    s = pynbody.new(gas=len(xyz))
    s["pos"] = SimArray(xyz + 0.5, "kpc")
    s["mass"] = SimArray(np.full(len(xyz), 2.0), "Msol")
    s["vel"] = SimArray(np.sin(np.pi / 2 * xyz[:, :1]) * [2, 0, 0], "km s^-1")
    x, y, z = [Bin1D(a, edges=np.arange(n + 1)) for a, n in zip("xyz", (4, 2, 3), strict=True)]
    grid = z @ x @ y
    sources = Pipeline(
        {"velocity": ParticleDeposit(grid, "vel", weight_field="mass"), "density": ParticleDeposit(grid)}
    )
    node = DensityVelocitySpectrum(SimArray([0, 0.002], "pc^-1"), source=sources)
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(node.signature_key)(s)))
    np.testing.assert_allclose(data["longitudinal_energy"], [2])
    np.testing.assert_allclose(data["transverse_energy"], [0], atol=1e-29)
    inputs = sources(s)
    inputs["density"]["edges"][0][0] = -1
    with pytest.raises(ValueError):
        node.process(inputs)
