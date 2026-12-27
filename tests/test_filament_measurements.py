"""Physical controls on profiles and moving, directed cross sections."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.properties import (
    FilamentProfile,
    FilamentSkeleton,
    FilamentTransport,
    ParticleDeposit,
    PlanarTransport,
    angular_momentum_flux,
    filament_frame,
    filament_graph,
    filament_profile,
    filament_transport,
    surface_transport,
    triangular_surface,
)


def line():
    return filament_graph([[0, 0, -2], [0, 0, 2]], [[0, 1]])


def test_physical_curvature_and_local_orthogonal_frame():
    theta = np.linspace(0, np.pi, 51)
    p = np.column_stack([3 * np.cos(theta), 3 * np.sin(theta), np.zeros_like(theta)])
    g = filament_graph(p, np.column_stack([np.arange(50), np.arange(1, 51)]))
    q = filament_frame(g)
    np.testing.assert_allclose(q["curvature"][1:-1], 1 / 3, rtol=0.002)
    np.testing.assert_allclose(np.cross(q["tangent"], q["normal"]), q["binormal"], atol=1e-12)
    np.testing.assert_allclose(q["ds"].sum(), 3 * np.pi, rtol=0.001)


@pytest.mark.parametrize("dim", [2, 3])
def test_gaussian_line_mass_width_and_named_values(dim):
    x = np.arange(-8, 8.01, 0.125)
    edges = np.append(x - 0.0625, x[-1] + 0.0625)
    coord = np.meshgrid(*([x] * (dim - 1) + [np.arange(-3, 4)]), indexing="ij")
    r2 = sum(t**2 for t in coord[:-1])
    density = SimArray(2 * np.exp(-r2 / 2), f"Msol kpc^-{dim}")
    grid = {
        "axes": tuple("xyz"[:dim]),
        "edges": (edges,) * (dim - 1) + (np.arange(-3.5, 4),),
        "density": density,
        "values": SimArray(coord[-1] + 17, "K"),
    }
    g = line() if dim == 3 else filament_graph([[0, -2], [0, 2]], [[0, 1]])
    q = filament_profile(g, np.linspace(0, 6, 101), density=grid, fields={"temp": grid}, spacing=0.5)
    np.testing.assert_allclose(q["line_mass"].in_units("Msol kpc^-1"), 2 * (2 * np.pi) ** ((dim - 1) / 2), rtol=0.004)
    np.testing.assert_allclose(q["width"], 2 * np.sqrt(2 * np.log(2)), rtol=0.004)
    np.testing.assert_allclose(q["axis"]["temp"].in_units("K"), q["frame"]["s"].view(np.ndarray) + 15)
    np.testing.assert_allclose(q["profile"]["temp"][:, 30], q["axis"]["temp"])
    assert np.all(q["coverage"]["density"] == 1)


def test_axial_flux_moving_boundary_reversed_orientation_and_alignment():
    vel = SimArray([1, 0, 5], "kpc Gyr^-1")
    rho = SimArray(2.0, "Msol kpc^-3")
    surf = SimArray([0, 0, 2], "kpc Gyr^-1")
    q = filament_transport(
        line(), vel, rho, 1, spacing=1, surface_velocity=surf, magnetic_field=SimArray([0, 0, -3], _GAUSS)
    )
    d, w = q["disk"], q["side"]
    np.testing.assert_allclose(d["area"].in_units("kpc^2"), np.pi)
    np.testing.assert_allclose(w["area"].sum(), 8 * np.pi)
    np.testing.assert_allclose(d["mass"]["net"].in_units("Msol Gyr^-1"), 6 * np.pi)
    np.testing.assert_allclose(d["momentum"]["net"][:, 2].in_units("Msol kpc Gyr^-2"), 30 * np.pi)
    np.testing.assert_allclose(w["mass"]["net"].in_units("Msol Gyr^-1"), 0, atol=1e-12)
    np.testing.assert_allclose(d["magnetic_alignment"], 1)
    rev = filament_transport(line(), vel, rho, 1, spacing=1, surface_velocity=surf, reverse=True)
    np.testing.assert_allclose(rev["disk"]["mass"]["inflow"], -d["mass"]["net"])


@pytest.mark.parametrize("boundary", [2.0, 7.0, 5.0])
def test_disk_and_triangle_share_advection_in_translating_frames(boundary):
    # Uniform flow integrates to the same result for equal area and first moment.
    g = filament_graph([[2, -1, 0], [2, -1, 2]], [[0, 1]])
    origin = SimArray([500.0, 1000.0, -250.0], "pc")
    y = -1 - np.pi / 3
    mesh = triangular_surface([[1, y, 0], [3, y, 0], [2, y + np.pi, 0]], [[0, 1, 2]])
    v = SimArray([1, -3, 5.0], "km s^-1")
    u = SimArray([-2, 1, boundary], "km s^-1")
    w = SimArray([3, -4, 1.0], "km s^-1")
    rho = SimArray(2.0, "Msol kpc^-3")
    face = surface_transport(mesh, v, rho, center=origin, surface_velocity=u)
    disk = filament_transport(g, v, rho, 1, center=origin, surface_velocity=u)["disk"]

    def compare(face_terms, disk_terms, keys):
        for key in keys:
            for term in ("net", "inflow", "outflow"):
                expected = face_terms[key][term]
                np.testing.assert_allclose(disk_terms[key][term].in_units(expected.units)[0], expected, atol=0)

    compare(face, disk, ("mass", "angular_momentum", "kinetic"))
    np.testing.assert_allclose(face["angular_momentum"]["center"].in_units("pc"), origin)

    moving = angular_momentum_flux(mesh, v, rho, center=origin, surface_velocity=u, frame_velocity=w)
    shifted = filament_transport(g, v - w, rho, 1, center=origin, surface_velocity=u - w)["disk"]
    compare(moving, shifted, ("mass", "angular_momentum"))
    np.testing.assert_allclose(moving["mass"]["net"], face["mass"]["net"])
    change = moving["angular_momentum"]["net"] - face["angular_momentum"]["net"]
    lever = np.array([1.5, -2.0, 0.25])
    rate = np.asarray(face["mass"]["net"].in_units("Msol yr^-1"))
    expected = -rate * np.cross(lever, np.asarray(w))
    np.testing.assert_allclose(change.in_units("Msol yr^-1 kpc km s^-1"), expected, atol=abs(rate) * 1e-13)


def test_inward_flow_and_spin_advected_by_uniform_stream():
    x = np.arange(-3, 4, dtype=float)
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    v = np.stack([-X - 3 * Y, -Y + 3 * X, np.full_like(Z, 4)], axis=-1)
    grid = {
        "axes": tuple("zxy"),
        "edges": (np.arange(-3.5, 4),) * 3,
        "values": SimArray(v.transpose(2, 0, 1, 3), "kpc Gyr^-1"),
    }
    q = filament_transport(line(), grid, SimArray(1.0, "Msol kpc^-3"), 1, spacing=1)
    np.testing.assert_allclose(q["side"]["mass"]["inflow"].in_units("Msol Gyr^-1").sum(), -8 * np.pi)
    np.testing.assert_allclose(q["side"]["radial_velocity"].in_units("kpc Gyr^-1"), -1)
    np.testing.assert_allclose(q["side"]["azimuthal_velocity"].in_units("kpc Gyr^-1"), 3)
    np.testing.assert_allclose(q["disk"]["angular_momentum"]["net"][:, 2].in_units("Msol kpc^2 Gyr^-2"), 6 * np.pi)
    with pytest.raises(ValueError, match="three|3-D"):
        filament_transport(filament_graph([[0, 0], [0, 2]], [[0, 1]]), grid, SimArray(2, "Msol kpc^-3"), 1)


def test_deposition_shared_recipes_and_portable_results():
    p = np.indices((7, 7, 11)).reshape(3, -1).T - [3, 3, 5]
    sim = pynbody.new(gas=len(p))
    sim["pos"] = SimArray(p.astype(float), "kpc")
    sim["mass"] = SimArray(np.where((p[:, :2] == 0).all(axis=1), 5.0, 1.0), "Msol")
    sim["vel"] = SimArray(np.tile([0.0, 0.0, 12.0], (len(p), 1)), "km s^-1")
    x, y, z = [Bin1D(a, edges=np.arange(-n - 0.5, n + 1)) for a, n in zip("xyz", [3, 3, 5], strict=True)]
    plan = z @ x @ y
    mass = ParticleDeposit(plan)
    vel = ParticleDeposit(plan, "vel", weight_field="mass")
    g = FilamentSkeleton(3, source=mass)
    source = Pipeline({"skeleton": g, "density": mass, "velocity": vel})
    recipe = Pipeline(
        {"graph": g, "profile": FilamentProfile([0, 1, 2], source=source), "flux": FilamentTransport(1, source=source)}
    )
    restored = CalculatorBase.from_key(recipe.signature_key)
    codec = ValueCodec(portable_only=True)
    a = codec.decode(codec.encode(restored(sim)))
    np.testing.assert_allclose(a["graph"]["length"], [10])
    np.testing.assert_allclose(a["profile"]["axis"]["density"], 5)
    np.testing.assert_allclose(a["flux"]["disk"]["axial_velocity"], 12)


@pytest.mark.parametrize("vector", [False, True])
def test_station_budgets_equal_separate_signed_patches_with_missing_support(vector):
    from pynbodyext.extensions.postprocessors._surface_transport import _budget

    rng = np.random.default_rng(6704)
    area = rng.uniform(0.01, 1, size=(13, 23))
    velocity = rng.normal(size=area.shape)
    flux = area * velocity
    if vector:
        flux = flux[..., None] * rng.normal(size=(*area.shape, 3))
        flux[3, 2, 1] = np.nan
    flux[0] = np.nan
    flux[2, 4:7] = np.nan
    unit = "Msol yr^-1"
    expected = [_budget(a, x, unit, v) for a, x, v in zip(area, flux, velocity, strict=True)]
    actual = _budget(area, flux, unit, velocity)
    for k in ("valid", "coverage", "valid_area", "net", "inflow", "outflow", "face_flux"):
        np.testing.assert_allclose(
            actual[k], np.stack([np.asarray(row[k]) for row in expected]), rtol=2.0e-14, atol=1.0e-14, equal_nan=True
        )
    assert actual["coverage"][0] == 0 and np.isnan(actual["net"][0]).all()


def test_periodic_angular_momentum_origin_tracks_the_unwrapped_image():
    g = filament_graph([[9, 0, 0], [1, 0, 0]], [[0, 1]], boxsize=10)
    v = SimArray([2.0, 3.0, 0.0], "kpc Gyr^-1")
    rho = SimArray(1.0, "Msol kpc^-3")
    f = filament_transport(g, v, rho, 0.5, spacing=0.5, center=[10.0, 0.0, 0.0])
    r = filament_transport(g, v, rho, 0.5, spacing=0.5, center=[0.0, 0.0, 0.0], reverse=True)
    np.testing.assert_allclose(f["frame"]["position"][:, 0], r["frame"]["position"][::-1, 0] + 10.0)
    for key, sign in (("disk", -1), ("side", 1)):
        forward = f[key]["angular_momentum"]["net"].in_units("Msol kpc^2 Gyr^-2")
        backward = r[key]["angular_momentum"]["net"].in_units("Msol kpc^2 Gyr^-2")
        np.testing.assert_allclose(forward, sign * backward[::-1], atol=1.0e-12)


@pytest.mark.parametrize("speed", [-17.0, 17.0])
def test_disk_agrees_with_paired_particle_slabs_for_a_uniform_flow(speed):
    radius, half, rho = 1.7, 0.65, 3.5
    v = SimArray([4.0, 2.0, speed], "km s^-1")
    disk = filament_transport(line(), v, SimArray(rho, "Msol kpc^-3"), radius, spacing=2)["disk"]
    sim = pynbody.new(gas=2)
    sim["pos"] = SimArray([[0, 0, -half / 2], [0, 0, half / 2]], "kpc")
    sim["vel"] = SimArray(np.broadcast_to(np.asarray(v), (2, 3)).copy(), v.units)
    sim["mass"] = SimArray(np.full(2, np.pi * radius**2 * half * rho), "Msol")
    slabs = PlanarTransport([0, half])(sim)
    # The lower slab has the opposite normal. Both sample the same aperture.
    for budget, field in (("mass", "mass_flux_by_side"), ("kinetic", "kinetic_energy_flux_by_side")):
        pair = slabs[field]
        low, high = np.asarray(pair)[0, 0]
        net = disk[budget]["net"].in_units(pair.units)
        np.testing.assert_allclose(net, 0.5 * (high - low), rtol=1e-13, atol=0)
        assert np.all(np.sign(net) == np.sign(speed))
