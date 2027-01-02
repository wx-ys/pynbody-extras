"""Geometry must not depend on hidden values, borrowed indices or other shells."""

import numpy as np
import pynbody
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    angular_momentum_flux,
    iso_surface,
    surface_mass_flux,
    surface_volume_flux,
    surface_integral,
    surface_statistics,
    surface_transport,
    triangular_surface,
    virial_surface,
)


def triangle():
    return np.array([[0.0, 0, 0], [2, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]])


def test_input_mutation_cannot_reverse_only_the_face_table():
    xyz, faces = triangle()
    mesh = triangular_surface(xyz, faces)
    xyz[1, 0] = 8
    faces[:] = [0, 2, 1]
    expected_xyz, expected_faces = triangle()
    np.testing.assert_array_equal(mesh["faces"], expected_faces)
    np.testing.assert_array_equal(mesh["vertices"], expected_xyz)
    v = SimArray([0.0, 0.0, 1.0], "kpc Gyr^-1")
    rebuilt = triangular_surface(mesh["vertices"], mesh["faces"])
    for result in (mesh, rebuilt):
        np.testing.assert_allclose(surface_volume_flux(result, v)["net"].in_units("kpc^3 Gyr^-1"), 1)


@pytest.mark.parametrize("indices", [[[0, 1, 2]], [[0, 2, 1]]])
def test_missing_index_cannot_choose_a_flux_sign(indices):
    xyz, _ = triangle()
    with pytest.raises(ValueError, match="masked"):
        triangular_surface(xyz, np.ma.array(indices, mask=True))
    with pytest.raises(ValueError, match="mask"):
        triangular_surface(xyz, [[0, 1, np.ma.array(2, mask=True)]])


@pytest.mark.parametrize("hidden", [0.0, 1.0])
def test_hidden_plane_never_generates_extra_contours(hidden):
    values = np.zeros((5, 2, 2))
    values[0], values[2] = 1, hidden
    field = np.ma.array(values, mask=False)
    field.mask[2] = True
    grid = {"density": field, "axes": tuple("xyz"), "edges": tuple(np.arange(n + 1) for n in values.shape)}
    np.testing.assert_allclose(iso_surface(grid, 0.5)["area"], 1)
    layers = list(values)
    layers[2] = field[2]
    with pytest.raises(ValueError, match="mask"):
        iso_surface(dict(grid, density=layers), 0.5)


@pytest.mark.parametrize(
    "fn",
    [
        lambda s, v, rho: surface_volume_flux(s, v),
        lambda s, v, rho: surface_integral(s, v),
        lambda s, v, rho: surface_statistics(s, {"rho": rho}),
        surface_transport,
        angular_momentum_flux,
        virial_surface,
    ],
)
def test_geometry_is_checked_before_sampling_or_coverage(fn):
    mesh = triangular_surface(*triangle())
    v, rho = SimArray([0.0, 0.0, 1.0], "km s^-1"), SimArray(1.0, "Msol kpc^-3")
    for invalid in (
        dict(mesh, normals=np.ma.array(-mesh["normals"], mask=True)),
        dict(mesh, normals=-mesh["normals"]),
        dict(mesh, faces=mesh["faces"][:, ::-1]),
        dict(mesh, centroids=mesh["centroids"] * 0),
        dict(mesh, face_area=mesh["face_area"] * 2),
        dict(mesh, area=SimArray([1.0], "kpc^2")),
    ):
        with pytest.raises(ValueError, match="masked|geometry|surface"):
            fn(invalid, v, rho)


def test_vector_and_weight_are_calibrated_before_powers_can_cancel():
    a, b = pynbody.new(gas=1), pynbody.new(gas=1)
    a.properties["a"], b.properties["a"] = 0.5, 1.0
    vector = SimArray([0.0, 0.0, 1.0], "a kpc Gyr^-1", sim=a)
    weight = SimArray(1.0, "a^-1 Msol kpc^-3", sim=b)
    mesh = triangular_surface(*triangle())
    rate = surface_integral(mesh, vector, weight=weight)
    physical = surface_transport(mesh, vector, weight)["mass"]
    for result in (rate, physical):
        np.testing.assert_allclose(result["net"].in_units("Msol Gyr^-1"), 0.5)
    # Supplied columns may be expressed in equivalent physical units.
    mesh["face_area"] = mesh["face_area"].in_units("pc^2")
    np.testing.assert_allclose(surface_integral(mesh, vector)["net"].in_units("kpc^3 Gyr^-1"), 0.5)


def two_shells(reverse=False, offset=12.0):
    vertices = np.array([[0.0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    small = (faces[:, ::-1] if reverse else faces) + 4
    return triangular_surface(np.vstack([2 * vertices, vertices + [offset, 0, 0]]), np.vstack([faces, small]))


def test_enclosed_volume_is_independent_of_the_virial_moment_origin():
    # Each right tetrahedron has volume (2 * 1 * 3) / 6 times its linear scale cubed.
    separation = 1e12
    mesh = two_shells(offset=separation)
    for origin in (0.0, separation, -separation):
        report = virial_surface(mesh, center=[origin, 0, 0])
        assert report.closed and report.outward
        np.testing.assert_allclose(report.volume.in_units("kpc^3"), 2**3 + 1, rtol=1e-14)


@pytest.mark.parametrize("reverse", [False, True])
def test_each_closed_shell_must_face_outward_even_when_total_signed_volume_is_positive(reverse):
    mesh = two_shells(reverse)
    v = SimArray(np.zeros((8, 3)), "kpc Gyr^-1")
    v[4:] = np.asarray(mesh["centroids"])[4:] - [12, 0, 0]
    rho = SimArray(1.0, "Msol kpc^-3")
    result = angular_momentum_flux(mesh, v, rho)
    assert result["closed"]
    assert result["outward"] == (not reverse)
    # The unit tetrahedron has volume 1 and div(v) = 3. Never silently flip the mesh.
    rate = surface_mass_flux(mesh, v, density=rho)["net"].in_units("Msol Gyr^-1")
    np.testing.assert_allclose(rate, -3 if reverse else 3)
    if reverse:
        with pytest.raises(ValueError, match="outward"):
            virial_surface(mesh, v, rho)


def density_grid():
    return {
        "axes": tuple("xyz"),
        "edges": (np.arange(3), np.arange(2), np.array([-0.5, 0.5])),
        "density": SimArray(np.array([-1.0, 11.0])[:, None, None], "Msol kpc^-3"),
    }


def test_negative_density_cannot_disappear_inside_a_positive_interpolation():
    mesh = triangular_surface(*triangle())
    v = SimArray([0.0, 0.0, 1.0], "kpc Gyr^-1")
    grid = density_grid()
    # x = 2/3 gives a positive interpolation of -1 and 11. A general weight may have either sign.
    signed = surface_integral(mesh, v, weight=grid, weight_field="density")
    np.testing.assert_allclose(signed["net"].in_units("Msol Gyr^-1"), 1)
    for fn in (surface_mass_flux, surface_transport, angular_momentum_flux, virial_surface):
        with pytest.raises(ValueError, match="nonnegative"):
            fn(mesh, v, density=grid)
    grid["density"] = np.ma.array(grid["density"], mask=[[[True]], [[False]]])
    assert surface_transport(mesh, v, grid)["mass"]["coverage"] == 0


def test_velocity_channel_metadata_conflicts_with_spatial_geometry():
    mesh = triangular_surface(*triangle())
    v = SimArray([0.0, 0.0, 1.0], "kpc Gyr^-1")
    grid = density_grid()
    grid["density"][:] = 7
    grid["velocity_edges"] = SimArray([0.0, 1.0], "km s^-1")
    with pytest.raises(ValueError, match="spatial"):
        surface_transport(mesh, v, grid)
    with pytest.raises(ValueError, match="spatial"):
        iso_surface(grid, 2)


def test_statistics_retain_each_native_scale_after_detachment():
    from pynbodyext.calculate.store.base import ValueCodec

    mesh = triangular_surface(*triangle())
    early, late = pynbody.new(gas=1), pynbody.new(gas=1)
    early.properties["a"], late.properties["a"] = 0.5, 1.0
    columns = {key: SimArray(1.0, "a^-2 K", sim=clock) for key, clock in [("early", early), ("late", late)]}
    stats = surface_statistics(mesh, columns)
    early.properties["a"] = late.properties["a"] = 0.25
    codec = ValueCodec(portable_only=True)
    restored = codec.decode(codec.encode(stats))
    for key, expected in (("early", 4.0), ("late", 1.0)):
        datum = restored[key]
        assert datum["mean"].units == columns[key].units
        np.testing.assert_allclose(datum["mean"].in_units("K", **datum["conversion_context"]), expected)


@pytest.mark.parametrize("hidden", [0.0, 5.0])
def test_missing_vertex_coordinates_are_rejected_before_reconstruction(hidden):
    xyz, faces = triangle()
    mesh = triangular_surface(xyz, faces)
    vertices = np.ma.array(SimArray(xyz, "kpc"), mask=False)
    vertices.data[1, 0] = hidden
    vertices.mask[1, 0] = True
    with pytest.raises(ValueError, match="masked"):
        triangular_surface(vertices, faces)
    with pytest.raises(ValueError, match="masked"):
        surface_volume_flux(dict(mesh, vertices=vertices), SimArray([0.0, 0.0, 1.0], "km s^-1"))
