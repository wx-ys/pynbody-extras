"""Oriented volume, advection and applied stress controls in physical units."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.properties import (
    AngularMomentumFlux,
    IsoSurface,
    ParticleDeposit,
    ParticleSample,
    angular_momentum_budget,
    angular_momentum_flux,
    surface_transport,
    triangular_surface,
)

SPEED = "km s^-1"
DENSITY = "Msol kpc^-3"
TORQUE = "Msol km^2 s^-2"
PRESSURE = TORQUE + " kpc^-3"


def tetrahedron(invert=False):
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vertices = [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]]
    return triangular_surface(vertices, faces[:, ::-1] if invert else faces)


def sample():
    sim = pynbody.new(gas=1)
    sim["pos"] = SimArray([[0.2, 0.2, 0.2]], "kpc")
    sim["vel"] = SimArray([[0.0, 0.0, 0.0]], SPEED)
    sim["mass"] = SimArray([2.0], "Msol")
    sim["iord"] = np.array([1], dtype=int)
    return ParticleSample([1], fields={"mass": "Msol"})(sim)


@pytest.mark.parametrize("invert", [False, True])
def test_uniform_stress_and_advection_cancel_on_closed_mesh(invert):
    mesh = tetrahedron(invert)
    velocity = SimArray([1.0, 2.0, 3.0], SPEED)
    field = SimArray([1e-10, -3e-10, 2e-10], _GAUSS)
    flux = angular_momentum_flux(
        mesh, velocity, SimArray(2.0, DENSITY), pressure=SimArray(3.0, PRESSURE), magnetic_field=field
    )
    assert flux["closed"] and flux["outward"] == (not invert)
    for key in ("pressure_torque", "magnetic_torque", "angular_momentum"):
        assert flux[key]["coverage"] == 1
        np.testing.assert_allclose(flux[key]["net"].in_units(TORQUE), 0, atol=5e-13)
    if not invert:
        result = angular_momentum_budget([sample(), sample()], [0, 1], mode="eulerian", fluxes={0: flux, 1: flux})
        assert result.surface_verified.all()
        np.testing.assert_allclose(result.residual, 0, atol=5e-15)
        assert set(result.terms) == {"pressure", "magnetic", "boundary", "translation", "rotation"}


def test_signed_maxwell_tension_and_pressure_traction():
    mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    r = [2 / 3, 1 / 3, 0]
    b = SimArray([2e-10, 0.0, 3e-10], _GAUSS)
    pressure = SimArray(2.0, PRESSURE)
    flux = angular_momentum_flux(
        mesh, SimArray([0, 0, 0], SPEED), SimArray(0.0, DENSITY), magnetic_field=b, pressure=pressure
    )
    # n = +z. Tension along x and the magnetic pressure correction along z.
    traction = np.array([6, 0, 2.5]) * 1.0e-20 / (4 * np.pi)
    expected = np.cross(r, traction) * units.Unit("g cm^-1 s^-2").ratio(PRESSURE)
    np.testing.assert_allclose(flux["magnetic_torque"]["net"].in_units(TORQUE), expected)
    np.testing.assert_allclose(flux["pressure_torque"]["net"], np.cross(r, [0, 0, -2]))
    data = angular_momentum_budget(
        [sample(), sample()], SimArray([0.0, 1.0], "kpc s km^-1"), mode="eulerian", fluxes={0: flux, 1: flux}
    )
    np.testing.assert_allclose(data.terms["magnetic"][0], expected)
    np.testing.assert_allclose(data.terms["pressure"][0], np.cross(r, [0, 0, -2]))
    assert not data.surface_verified.any()


def test_crossing_speed_and_carried_velocity_have_independent_frames():
    mesh = tetrahedron()
    velocity = np.array([1, -2, 3.0])
    bulk, moving = np.array([1, 0, 0.0]), np.array([0, 0, 2.0])
    center = [0.2, 0, 0.3]

    def measure(boost):
        return angular_momentum_flux(
            mesh,
            SimArray(velocity + boost, SPEED),
            SimArray(2, DENSITY),
            center=center,
            frame_velocity=SimArray(bulk + boost, SPEED),
            surface_velocity=SimArray(moving + boost, SPEED),
        )

    reference = measure(np.zeros(3))
    boosted = measure(np.array([20.0, -15.0, 75.0]))
    for key in ("mass", "angular_momentum"):
        for field in ("face_flux", "inflow", "outflow", "net"):
            np.testing.assert_allclose(reference[key][field], boosted[key][field])
    area = np.asarray(mesh["face_area"])
    rate = 2 * area * (np.asarray(mesh["normals"]) @ (velocity - moving))
    transport = rate[:, None] * np.cross(np.asarray(mesh["centroids"]) - center, velocity - bulk)
    np.testing.assert_allclose(reference["angular_momentum"]["face_flux"].in_units(TORQUE), transport)
    with pytest.raises(ValueError, match="center"):
        angular_momentum_budget([sample()] * 2, [0, 1], mode="eulerian", fluxes={0: reference, 1: reference})
    with pytest.raises(ValueError, match="frame_velocity"):
        angular_momentum_budget(
            [sample()] * 2, [0, 1], mode="eulerian", fluxes={0: reference, 1: reference}, center=center
        )


def test_surface_transport_retains_origin_for_reuse_and_mismatch_detection():
    center = (1, 0, 0)
    args = (tetrahedron(), SimArray([1.0, 3.0, 2.0], SPEED), SimArray([2.0, 1.0, 4.0, 8.0], DENSITY))
    raw = surface_transport(*args, center=center)
    dedicated = angular_momentum_flux(*args, center=center)
    np.testing.assert_allclose(raw["angular_momentum"]["face_flux"], dedicated["angular_momentum"]["face_flux"])
    data = angular_momentum_budget(
        [sample()] * 2, SimArray([0, 1], "kpc s km^-1"), mode="eulerian", fluxes={0: raw, 1: raw}, center=center
    )
    np.testing.assert_allclose(data.terms["boundary"][0], -dedicated["angular_momentum"]["net"].in_units(TORQUE))
    with pytest.raises(ValueError, match="center"):
        angular_momentum_budget([sample()] * 2, [0, 1], mode="eulerian", fluxes={0: raw, 1: raw})


def test_independent_area_support_is_never_rescaled():
    mesh = tetrahedron()
    rho = SimArray([1.0, 2.0, 3.0, np.nan], DENSITY)
    p = SimArray([np.nan, np.nan, np.nan, 2.0], PRESSURE)
    b = SimArray(np.full((4, 3), np.nan), _GAUSS)
    f = angular_momentum_flux(mesh, SimArray([1.0, 0.0, 0.0], SPEED), rho, pressure=p, magnetic_field=b)
    area = np.asarray(mesh["face_area"])
    assert f["angular_momentum"]["coverage"] == pytest.approx(area[:3].sum() / area.sum())
    assert f["pressure_torque"]["coverage"] == pytest.approx(area[3] / area.sum())
    np.testing.assert_allclose(f["pressure_torque"]["net"], f["pressure_torque"]["face_torque"][3])
    assert f["magnetic_torque"]["coverage"] == 0
    assert np.isnan(f["magnetic_torque"]["net"]).all()
    result = angular_momentum_budget([sample()] * 2, [0, 1], mode="eulerian", fluxes={0: f, 1: f})
    assert not result.valid[0]
    assert np.isnan(result.residual).all()
    with pytest.raises(ValueError, match="twice"):
        angular_momentum_budget(
            [sample()] * 2,
            [0, 1],
            mode="eulerian",
            fluxes={0: f, 1: f},
            torques={"pressure": SimArray(np.zeros((2, 3)), TORQUE)},
        )


def test_postprocessor_on_grids_replays_and_retains_velocity_units():
    sim = pynbody.new(gas=8)
    sim["pos"] = SimArray(np.indices((2, 2, 2)).reshape(3, -1).T + 0.5, "kpc")
    sim["mass"] = SimArray([3] * 4 + [1] * 4, "Msol")
    sim["vel"] = SimArray(np.tile([2.0, 1.0, 4.0], (8, 1)), SPEED)
    x, y, z = [Bin1D(letter, edges=[0, 1, 2]) for letter in "xyz"]
    grid = z @ x @ y
    mass = ParticleDeposit(grid)
    inputs = Pipeline(
        {
            "surface": IsoSurface(2, source=mass),
            "velocity": ParticleDeposit(grid, "vel", weight_field="mass"),
            "density": mass,
        }
    )
    op = AngularMomentumFlux(frame_velocity=SimArray([1000, 0, 0], "m s^-1"), source=inputs)
    codec = ValueCodec(portable_only=True)
    output = codec.decode(codec.encode(CalculatorBase.from_key(op.signature_key)(sim)))
    np.testing.assert_allclose(output["frame_velocity"].in_units(SPEED), [1, 0, 0])
    np.testing.assert_allclose(
        output["angular_momentum"]["net"].in_units(TORQUE), 4 * np.cross([1, 1, 1], [1, 1, 4]), atol=1e-13
    )
