"""Grid hierarchies, oriented triangulations and fluxes in physical coordinates."""

import numpy as np
import pynbody
import pytest
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, CalculatorBase, Pipeline
from pynbodyext.calculate.store.base import ValueCodec
from pynbodyext.properties import (
    GridClumps,
    IsoSurface,
    ParticleClumps,
    SurfaceMassFlux,
    clump_tree,
    grid_clumps,
    iso_surface,
    surface_mass_flux,
    surface_volume_flux,
    triangular_surface,
)


def plane():
    # Nonuniform physical axes in z, x, y storage order.
    coords = [np.array([-1.0, 0.0, 1.0, 2.0]), np.array([-2.0, -1.0, 0.0, 1.0, 2.0]), np.array([0.0, 1.0, 3.0])]
    z, x, y = np.meshgrid(*[(c[1:] + c[:-1]) / 2 for c in coords], indexing="ij")
    return {
        "axes": ("z", "x", "y"),
        "edges": tuple(SimArray(e * 1000, "pc") for e in coords),
        "density": SimArray(3 - x, "Msol kpc^-3"),
        "velocity": SimArray(np.stack([y, z, x], axis=-1), "kpc yr^-1"),
    }


@pytest.mark.parametrize("level", [2.5, 2.8, 3.5, 4.1])
def test_oriented_plane_area_and_exact_grid_ties(level):
    mesh = iso_surface(plane(), level)
    np.testing.assert_allclose(mesh["vertices"][:, 0], 3 - level)
    np.testing.assert_allclose(mesh["normals"], np.tile([1, 0, 0], (len(mesh["faces"]), 1)), atol=1e-12)
    np.testing.assert_allclose(mesh["area"].in_units("pc^2"), 3e6)
    assert np.all(mesh["face_area"] > 0)
    assert len(np.unique(mesh["vertices"], axis=0)) == len(mesh["vertices"])
    flip = iso_surface(plane(), level, outward="increasing")
    np.testing.assert_allclose(flip["normals"][:, 0], -1)
    flux = surface_mass_flux(mesh, plane(), density=plane(), velocity_field="velocity")
    np.testing.assert_allclose(flux["net"].in_units("Msol yr^-1"), 3 * level * 1.25)
    np.testing.assert_allclose(flux["inflow"], 0)
    np.testing.assert_allclose(flux["net"], flux["outflow"])


def test_zero_thickness_ridge_cannot_produce_directed_transport():
    grid = plane()
    grid["density"][:] = np.array([0, 1, 0, 0])[None, :, None]
    mesh = iso_surface(grid, 1)
    assert len(mesh["faces"]) == 0
    velocity = SimArray([1.0, 0.0, 0.0], "kpc yr^-1")
    for level in (1, 1 - 1e-6):
        flux = surface_volume_flux(iso_surface(grid, level), velocity)
        np.testing.assert_allclose(flux["net"], 0, atol=1.0e-12)


def _sphere_flux(step):
    centers = np.arange(-8.0, 8.0 + step, step)
    e = np.append(centers - step / 2, 8 + step / 2)
    x, y, z = np.meshgrid(*(centers,) * 3, indexing="ij")
    data = {
        "axes": ("x", "y", "z"),
        "edges": (SimArray(e, "kpc"),) * 3,
        "temp": SimArray(100 - x * x - y * y - z * z, "K"),
    }
    mesh = iso_surface(data, "84 K", field="temp")
    surface = np.asarray(mesh["centroids"])
    assert np.all(np.sum(surface * mesh["normals"], axis=1) > 0)
    assert np.isclose(float(mesh["area"]), 4 * np.pi * 16, rtol=0.04)
    # Every edge of this closed triangular surface has exactly two incident faces.
    faces = mesh["faces"]
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    constant = surface_volume_flux(mesh, SimArray([1, 0, 0], "km s^-1"))
    np.testing.assert_allclose(constant["outflow"], -constant["inflow"], rtol=1.0e-12)
    expansion = surface_volume_flux(mesh, SimArray(surface, "kpc Gyr^-1"))
    # Linear interpolation gives a polyhedron. Its exact volume follows
    # independently from signed tetrahedra joining the faces to the origin.
    volume = np.linalg.det(np.asarray(mesh["vertices"])[faces]).sum() / 6
    flux = float(expansion["net"].in_units("kpc^3 Gyr^-1"))
    np.testing.assert_allclose(flux, 3 * volume, rtol=1.0e-12)
    return flux


def test_closed_surface_normals_and_divergence_identity():
    coarse, refined = _sphere_flux(1.0), _sphere_flux(0.5)
    exact = 4 * np.pi * 4**3
    assert abs(refined - exact) < abs(coarse - exact) / 3
    np.testing.assert_allclose(refined, exact, rtol=0.015)


def test_triangle_orientation_and_per_face_weight():
    mesh = triangular_surface(SimArray([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], "kpc"), [[0, 1, 2], [0, 1, 3]])
    result = surface_mass_flux(mesh, SimArray([0, 4, 3], "kpc Gyr^-1"), density=SimArray([2.0, 1.0], "Msol kpc^-3"))
    np.testing.assert_allclose(result["face_flux"].in_units("Msol Gyr^-1"), [12, -8])
    np.testing.assert_allclose(result["net"].in_units("Msol Gyr^-1"), 4)
    with pytest.raises(units.UnitsException):
        surface_volume_flux(mesh, SimArray([1, 2, 3], "K"))
    with pytest.raises(ValueError):
        triangular_surface(np.eye(3), [[0, 1, 1]])


def test_mass_transport_preserves_zero_and_reverses_with_face_orientation():
    vertices = SimArray([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.]], "kpc")
    velocity = SimArray([0., 0., 2.], "kpc Gyr^-1")
    rho = SimArray([3.], "Msol kpc^-3")
    outward = triangular_surface(vertices, [[0, 1, 2]])
    inward = triangular_surface(vertices, [[0, 2, 1]])
    positive = surface_mass_flux(outward, velocity, density=rho)
    negative = surface_mass_flux(inward, velocity, density=rho)
    zero = surface_mass_flux(inward, velocity, density=0 * rho)
    np.testing.assert_allclose(positive["outflow"].in_units("Msol Gyr^-1"), 6)
    np.testing.assert_allclose(negative["inflow"].in_units("Msol Gyr^-1"), -6)
    assert zero["net"].in_units("Msol Gyr^-1") == 0


def test_outside_masked_and_invalid_grids():
    grid = plane()
    for level in (0, 9):
        mesh = iso_surface(grid, level)
        assert mesh["vertices"].shape == (0, 3) and mesh["area"] == 0
        assert surface_volume_flux(mesh, SimArray([1.0, 2.0, 3.0], "km s^-1"))["net"] == 0
    grid["density"][:, 1, :] = np.nan
    assert iso_surface(grid, 3)["area"] == 0
    for bad in (dict(grid, axes=("x", "x", "z")), dict(grid, edges=grid["edges"][:2]), dict(grid, periodic=True)):
        with pytest.raises(ValueError):
            iso_surface(bad, 2)


def test_two_peaks_link_across_thresholds_and_tree_reuses_particle_groups():
    grid = plane()
    grid["density"][:] = 0
    grid["density"][0, :, 0] = [9, 1, 8, 7]
    data = grid_clumps(grid, [1, 6, 8])
    np.testing.assert_array_equal(data["parent"], [0, 1, 1, 2, 3])
    np.testing.assert_allclose(data["volume"].in_units("kpc^3"), [4, 1, 2, 1, 1])
    tree = clump_tree(data)
    assert tree.roots == (1,) and tree.leaves == (4, 5)
    assert tree.ancestors(5) == (3, 1) and tree.children(1) == (2, 3)
    assert tree.mask(4)[0, 0, 0] and tree.mask(4).sum() == 1
    sim = pynbody.new(gas=4)
    sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    sim["mass"][:] = 1
    sim["x"][:] = [0, 1, 2, 3]
    sim["rho"] = SimArray([9.0, 1, 8, 7], "Msol kpc^-3")
    particles = clump_tree(ParticleClumps(1.1, density_thresholds=[1, 6, 8], min_particles=1)(sim))
    assert particles.leaves == tree.leaves and particles.children(1) == tree.children(1)
    with pytest.raises(ValueError):
        tree.mask(0)


def test_pipeline_with_shared_deposition_and_portable_geometry():
    from pynbodyext.properties import ParticleDeposit

    sim = pynbody.new(gas=8)
    sim["pos"].units, sim["mass"].units, sim["vel"].units = "kpc", "Msol", "kpc yr^-1"
    sim["pos"][:] = np.indices((2, 2, 2)).reshape(3, -1).T + 0.5
    sim["mass"][:] = [3] * 4 + [1] * 4
    sim["vx"][:] = 2
    bins = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2]) @ Bin1D("z", edges=[0, 1, 2])
    grid = ParticleDeposit(bins)
    velocity = ParticleDeposit(bins, "vel", weight_field="mass", field_units="kpc yr^-1")
    mesh = IsoSurface("2 Msol kpc^-3", source=grid)
    flux = SurfaceMassFlux(source=Pipeline({"surface": mesh, "density": grid, "velocity": velocity}))
    calc = Pipeline({"clumps": GridClumps([1, 2], source=grid), "mesh": mesh, "flux": flux})
    codec = ValueCodec(portable_only=True)
    data = codec.decode(codec.encode(CalculatorBase.from_key(calc.signature_key)(sim)))
    assert data["clumps"]["count"].tolist() == [8, 4]
    np.testing.assert_allclose(data["flux"]["net"].in_units("Msol yr^-1"), 4)
    np.testing.assert_allclose(data["mesh"]["area"], 1)
