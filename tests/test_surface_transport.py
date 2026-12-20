"""Finite support, orientation and dimensional limits of surface diagnostics."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties.fields import ParticleDeposit
from pynbodyext.properties.magnetism import _GAUSS
from pynbodyext.properties.surface_transport import (
    SurfaceIntegral,
    SurfaceStatistics,
    SurfaceTransport,
    surface_integral,
    surface_statistics,
    surface_transport,
)
from pynbodyext.properties.surfaces import IsoSurface, surface_flux, triangular_surface


@pytest.fixture
def mesh():
    # Areas 2 and 1 kpc^2, normals +z and -y.
    return triangular_surface([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 1]], [[0, 1, 2], [0, 1, 3]])


def test_area_statistics_have_independent_support_per_field(mesh):
    data = surface_statistics(mesh, {"T": SimArray([300, 600], "K"), "Z": SimArray([np.nan, 0.4], "1")})
    np.testing.assert_allclose(data["T"]["mean"].in_units("K"), 400)
    np.testing.assert_allclose(data["T"]["dispersion"], np.sqrt(20000))
    np.testing.assert_allclose(data["T"]["integral"].in_units("K kpc^2"), 1200)
    np.testing.assert_allclose(data["Z"]["mean"], 0.4)
    np.testing.assert_allclose(data["Z"]["valid_area"].in_units("pc^2"), 1e6)
    assert data["Z"]["coverage"] == pytest.approx(1 / 3)
    assert np.isnan(data["Z"]["values"][0])


def test_arbitrary_vectors_preserve_units_signs_and_optional_weight(mesh):
    vector = SimArray([1.0, 3.0, 2.0], "erg cm^-2 s^-1")
    measured = surface_integral(mesh, vector, weight=SimArray([2.0, 4.0], "1"))
    np.testing.assert_allclose(measured["face_flux"].in_units("erg cm^-2 s^-1 kpc^2"), [8, -12])
    np.testing.assert_allclose(measured["net"].in_units("erg s^-1"), -4 * units.kpc.in_units("cm") ** 2)
    flip = triangular_surface(mesh["vertices"], mesh["faces"][:, ::-1])
    rev = surface_integral(flip, vector, weight=SimArray([2.0, 4.0], "1"))
    np.testing.assert_allclose(rev["outflow"], -measured["inflow"])
    np.testing.assert_allclose(rev["net"], -measured["net"])


def test_coverage_for_masks_no_support_and_empty_geometry(mesh):
    field = np.ma.array([[0.0, 0.0, 3.0], [0.0, 1.0, 0.0]], mask=[[True, False, False], [False] * 3])
    field.units = units.Unit("km s^-1")
    result = surface_integral(mesh, field)
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["net"] == -1
    field.mask = True
    missing = surface_integral(mesh, field)
    assert missing["coverage"] == 0
    assert np.isnan(missing["net"])
    empty = triangular_surface(np.empty((0, 3)), np.empty((0, 3), int))
    zero = surface_integral(empty, SimArray([1, 2, 3], "K"))
    assert zero["net"] == 0 and np.isnan(zero["coverage"])


def test_three_face_scalar_grid_does_not_become_constant_vector():
    mesh = triangular_surface(np.vstack([np.zeros(3), np.eye(3)]), [[0, 2, 1], [0, 1, 3], [0, 3, 2]])
    grid = {"axes": tuple("xyz"), "edges": ([0, 1],) * 3, "values": SimArray([[[2.0]]], "km s^-1")}
    with pytest.raises(ValueError, match="shape"):
        surface_integral(mesh, grid)


def test_positive_interpolation_cannot_conceal_negative_density():
    mesh = triangular_surface([[0, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2]])
    grid = {
        "axes": tuple("xyz"),
        "edges": ([-1, 0, 1], [0, 1], [0, 1]),
        "density": SimArray([[[-1.0]], [[5.0]]], "Msol kpc^-3"),
    }
    with pytest.raises(ValueError, match="nonnegative"):
        surface_transport(mesh, SimArray([1.0, 0.0, 0.0], "km s^-1"), grid)


def test_closed_surface_uniform_field_and_divergence_identity():
    mesh = triangular_surface(np.vstack([np.zeros(3), np.eye(3)]), [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    field = SimArray([1.0, 3.0, 4.0], _GAUSS)
    np.testing.assert_allclose(surface_integral(mesh, field)["net"], 0, atol=1.0e-14)
    result = surface_integral(mesh, mesh["centroids"])
    np.testing.assert_allclose(result["net"].in_units("kpc^3"), 3 / 6)


def test_transport_matches_original_and_pressure_work(mesh):
    velocity = SimArray([0, 4, 3], "km s^-1")
    density = SimArray([2, 1], "Msol kpc^-3")
    original = surface_flux(mesh, velocity, density=density)
    result = surface_transport(
        mesh,
        velocity,
        density,
        pressure=SimArray([6.0, 2.0], "Msol km^2 s^-2 kpc^-3"),
        internal_energy=SimArray([2.0, 8.0], "km^2 s^-2"),
        center=SimArray([0, 0, 1000], "pc"),
    )
    for key in ["face_flux", "inflow", "outflow", "net"]:
        np.testing.assert_allclose(result["mass"][key].in_units("Msol yr^-1"), original[key])
    np.testing.assert_allclose(result["kinetic"]["face_flux"].in_units("Msol km^3 s^-3 kpc^-1"), [150, -50])
    np.testing.assert_allclose(result["enthalpy"]["face_flux"].in_units("Msol km^3 s^-3 kpc^-1"), [60, -40])
    expected = np.cross(np.asarray(mesh["centroids"]) - [0, 0, 1], np.array([0, 4, 3])) * np.array([[12], [-4]])
    angular = result["angular_momentum"]
    np.testing.assert_allclose(angular["face_flux"].in_units("Msol km^2 s^-2"), expected)
    np.testing.assert_allclose(angular["outflow"] + angular["inflow"], angular["net"])


def test_moving_surface_and_sign_of_magnetic_energy_transport(mesh):
    velocity = SimArray([0.0, 0.0, 1.0], "km s^-1")
    density = SimArray(2.0, "Msol kpc^-3")
    result = surface_transport(mesh, velocity, density, surface_velocity=velocity)
    assert result["mass"]["net"] == 0 and result["kinetic"]["net"] == 0
    b = SimArray([2.0, 0.0, 3.0], _GAUSS)
    data = surface_transport(mesh, velocity, density, magnetic_field=b, ideal_mhd=True)
    np.testing.assert_allclose(data["magnetic"]["net"].in_units(_GAUSS + " kpc^2"), 6)
    np.testing.assert_allclose(
        data["poynting"]["net"].in_units("erg s^-1"), 8 * 1e5 * units.kpc.in_units("cm") ** 2 / (4 * np.pi)
    )
    parallel = surface_transport(mesh, SimArray([2.0, 0.0, 3.0], "km s^-1"), density, magnetic_field=b, ideal_mhd=True)
    np.testing.assert_allclose(parallel["poynting"]["net"], 0, atol=1.0e-12)


def test_input_errors_and_partial_budget(mesh):
    vel = SimArray([1.0, 2.0, 3.0], "km s^-1")
    rho = SimArray([1.0, np.nan], "Msol kpc^-3")
    with pytest.raises(ValueError, match="pressure"):
        surface_transport(mesh, vel, rho, internal_energy=SimArray(1.0, "km^2 s^-2"))
    with pytest.raises(ValueError, match="magnetic"):
        surface_transport(mesh, vel, rho, ideal_mhd=True)
    with pytest.raises(ValueError, match="nonnegative"):
        surface_transport(mesh, vel, -rho)
    with pytest.raises(ValueError):
        surface_integral(mesh, np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        surface_statistics(mesh, {"bad": vel})
    with pytest.raises(units.UnitsException):
        surface_transport(mesh, vel, SimArray(1.0, "K"))
    result = surface_transport(mesh, vel, rho)
    for key in ("kinetic", "mass", "angular_momentum"):
        assert result[key]["coverage"] == pytest.approx(2 / 3)


def test_pipeline_replay_on_reordered_axes():
    s = pynbody.new(gas=8)
    s["pos"] = SimArray(np.indices((2, 2, 2)).reshape(3, -1).T + 0.5, "kpc")
    s["mass"] = SimArray([3] * 4 + [1] * 4, "Msol")
    s["vel"] = SimArray(np.tile([10.0, -1.0, 0.0], (8, 1)), "km s^-1")
    s["temp"] = SimArray(np.full(8, 500.0), "K")
    a, b, c = [Bin1D(x, edges=[0, 1, 2]) for x in "zxy"]
    grid = a @ b @ c
    mass = ParticleDeposit(grid)
    speed = ParticleDeposit(grid, "vel", weight_field="mass")
    temp = ParticleDeposit(grid, "temp", weight_field="mass")
    mesh = IsoSurface("2 Msol kpc^-3", source=mass)
    recipe = Pipeline(
        {
            "stats": SurfaceStatistics(
                source=Pipeline({"surface": mesh, "temperature": temp, "density": mass}), fields={"density": "density"}
            ),
            "volume": SurfaceIntegral(source=Pipeline({"surface": mesh, "vector": speed})),
            "budget": SurfaceTransport(source=Pipeline({"surface": mesh, "velocity": speed, "density": mass})),
        }
    )
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(recipe.signature_key)(s)))
    np.testing.assert_allclose(data["stats"]["temperature"]["mean"], 500)
    np.testing.assert_allclose(data["stats"]["density"]["mean"], 2)
    np.testing.assert_allclose(data["volume"]["net"].in_units("km s^-1 kpc^2"), 10)
    np.testing.assert_allclose(data["budget"]["mass"]["net"].in_units("Msol km s^-1 kpc^-1"), 20)
