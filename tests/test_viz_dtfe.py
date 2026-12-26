"""Check the contiguous vertex volumes and periodic sampling of a DTFE tessellation."""

from itertools import product

import numpy as np
import pytest
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import ConvexHull, Delaunay

from pynbodyext.imaging.volume._dtfe import DelaunayMesh
from pynbodyext.util.voronoi import VoronoiIndex


def dense(mesh, points):
    offsets, ids, weights = mesh.weights(np.asarray(points, dtype=float))
    assert offsets.dtype == ids.dtype == np.intp
    assert weights.dtype == np.float64
    assert offsets[0] == 0 and offsets[-1] == len(ids) == len(weights)
    assert np.all(weights > 0)
    result = np.zeros((len(points), len(mesh.volumes)))
    np.add.at(result, (np.repeat(np.arange(len(points)), np.diff(offsets)), ids), weights)
    return result


def test_analytic_tetrahedron_and_outside_hull():
    vertices = np.vstack((np.zeros(3), np.diag([2.0, 3.0, 4.0])))
    mesh = DelaunayMesh(VoronoiIndex(vertices))
    np.testing.assert_allclose(mesh.volumes, np.ones(4))
    np.testing.assert_allclose(dense(mesh, vertices), np.eye(4))
    np.testing.assert_allclose(
        dense(mesh, [[0.5, 0.75, 1], [1, 1.5, 0], [3, 0, 0]]), [[0.25] * 4, [0, 0.5, 0.5, 0], [0] * 4]
    )
    offsets, ids, weights = mesh.weights(np.empty((0, 3)))
    np.testing.assert_array_equal(offsets, [0])
    assert ids.size == weights.size == 0


def test_irregular_hull_and_exact_mass_from_tetrahedral_quadrature():
    rng = np.random.default_rng(4021)
    sites = rng.random((27, 3))
    mesh = DelaunayMesh(VoronoiIndex(sites))
    assert np.all(mesh.volumes > 0)
    assert mesh.volumes.sum() == pytest.approx(ConvexHull(sites).volume)
    masses = rng.lognormal(size=len(sites))
    density = masses / mesh.volumes
    field = LinearNDInterpolator(sites, density)
    tetra = sites[field.tri.simplices]
    volume = np.abs(np.linalg.det(tetra[:, 1:] - tetra[:, :1])) / 6
    centroids = tetra.mean(axis=1)
    values = dense(mesh, centroids) @ density
    np.testing.assert_allclose(values, field(centroids), rtol=1e-11)
    np.testing.assert_allclose(volume @ values, masses.sum(), rtol=1e-12)


@pytest.mark.parametrize("count", [1, 2, 8, 46])
def test_periodic_anisotropic_boxes_and_integral_shifts(count):
    rng = np.random.default_rng(8711)
    side = np.array([0.75, 2.0, 3.25])
    sites = rng.random((count, 3)) * side
    points = rng.random((130, 3)) * side
    mesh = DelaunayMesh(VoronoiIndex(sites, side))
    assert np.all(mesh.volumes > 0)
    assert mesh.volumes.sum() == pytest.approx(side.prod(), rel=1e-12)
    np.testing.assert_allclose(dense(mesh, sites), np.eye(count), atol=1e-12)
    weights = dense(mesh, points)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-14)
    np.testing.assert_allclose(dense(mesh, points + side * [1, -3, 2]), weights, atol=1e-11)
    if count > 8:
        copies = np.array(list(product((-1, 0, 1), repeat=3))) * side
        images = (sites[None] + copies[:, None]).reshape(-1, 3)
        values = rng.normal(size=count)
        ref = LinearNDInterpolator(images, np.tile(values, len(copies)))
        np.testing.assert_allclose(weights @ values, ref(points), atol=1e-11)


def test_lattice_face_continuity_and_uniform_vertex_masses():
    sites = np.array(list(product(range(3), repeat=3))) / 3
    mesh = DelaunayMesh(VoronoiIndex(sites, 1))
    np.testing.assert_allclose(mesh.volumes, 1 / 27, atol=1e-12)
    rng = np.random.default_rng(917)
    for axis in range(3):
        points = rng.random((62, 3))
        points[-2, (axis + 1) % 3] = 1 - 1e-10  # edge
        points[-1] = 1 - 1e-10  # corner
        points[:, axis] = 1e-10
        left = dense(mesh, points)
        points[:, axis] = 1 - 1e-10
        np.testing.assert_allclose(left, dense(mesh, points), atol=1e-8)


def test_periodic_mass_integrated_on_independently_replicated_tetrahedra():
    # Select the tessellation by in-box centroids instead of building vertex stars.
    rng = np.random.default_rng(1092)
    side = np.array([1.3, 1.15, 1.0])
    sites = rng.random((96, 3)) * side
    masses = rng.lognormal(size=len(sites))
    mesh = DelaunayMesh(VoronoiIndex(sites, side))
    images = np.array(list(product((-1, 0, 1), repeat=3))) * side
    points = (sites[None] + images[:, None]).reshape(-1, 3)
    tetra = points[Delaunay(points).simplices]
    centers = tetra.mean(axis=1)
    inside = np.all((centers >= 0) & (centers < side), axis=1)
    positions = tetra[inside]
    volume = np.abs(np.linalg.det(positions[:, 1:] - positions[:, :1])) / 6
    basis = dense(mesh, centers[inside])
    np.testing.assert_allclose(volume @ basis, mesh.volumes, rtol=1e-12)
    np.testing.assert_allclose(volume @ (basis @ (masses / mesh.volumes)), masses.sum(), rtol=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_cospherical_lattice_interpolation_is_continuous_at_interior_faces(periodic):
    side = np.array([0.75, 1.5, 2.5])
    sites = np.array(list(product(range(3), repeat=3))) * side / 3
    mesh = DelaunayMesh(VoronoiIndex(sites, side if periodic else None))
    rng = np.random.default_rng(9412)
    for axis in range(3):
        points = rng.random((100, 3)) * side * 2 / 3
        points[:, axis] = side[axis] / 3 - 1e-10
        left = dense(mesh, points)
        points[:, axis] += 2e-10
        np.testing.assert_allclose(left, dense(mesh, points), atol=1e-8)


def test_rebasing_the_periodic_origin_keeps_the_same_simplex_weights():
    rng = np.random.default_rng(312)
    side = np.array([1.0, 2.0, 4.0])
    sites = rng.random((72, 3)) * side
    points = rng.random((120, 3)) * side
    offset = [0.8, 0.27, 1.0]
    reference = DelaunayMesh(VoronoiIndex(sites, side))
    rebased = DelaunayMesh(VoronoiIndex(sites + offset, side))
    np.testing.assert_allclose(reference.volumes, rebased.volumes, rtol=1e-12)
    np.testing.assert_allclose(dense(reference, points), dense(rebased, points + offset), atol=1e-12)


@pytest.mark.parametrize("sites", [[[0, 0, 0]], [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]])
def test_degenerate_finite_domain(sites):
    with pytest.raises(ValueError, match="three-dimensional"):
        DelaunayMesh(VoronoiIndex(sites))


@pytest.mark.parametrize(
    "points",
    [
        np.array([[0, 0, np.inf]]),
        np.ones((1, 4)),
        np.array([[1, 2, 3]], dtype=complex),
        np.ma.array([[1, 2, 3]], mask=True),
    ],
)
def test_invalid_queries(points):
    mesh = DelaunayMesh(VoronoiIndex(np.eye(4, 3)))
    with pytest.raises(ValueError):
        mesh.weights(points)
