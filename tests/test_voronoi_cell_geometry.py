"""Native finite-volume geometry against analytic cells and independent half spaces."""

from itertools import product

import numpy as np
import pytest
from native_helpers import require_native
from scipy.spatial import ConvexHull, HalfspaceIntersection

from pynbodyext.util.voronoi import VoronoiIndex


def _reference(sites, idx, side, periodic):
    # Intersect all bisectors, including non-nearest periodic images. Use
    # Qhull to reconstruct the hull and integrate it from a second origin.
    images = np.array(list(product((-1, 0, 1), repeat=3))) if periodic else np.zeros((1, 3))
    delta = (sites[None] - sites[idx] + images[:, None] * side).reshape(-1, 3)
    delta = delta[(delta != 0).any(axis=1)]
    planes = np.column_stack([delta, -0.5 * np.sum(delta**2, axis=1)])
    if not periodic:
        walls = np.column_stack([np.vstack([np.eye(3), -np.eye(3)]), np.r_[sites[idx] - side, -sites[idx]]])
        planes = np.vstack([planes, walls])
    vertices = HalfspaceIntersection(planes, np.zeros(3)).intersections
    origin = vertices.mean(axis=0)
    triangles = vertices[ConvexHull(vertices).simplices]
    volumes = np.abs(np.linalg.det(triangles - origin)) / 6
    centroid = np.average((triangles.sum(axis=1) + origin) / 4, weights=volumes, axis=0)
    return volumes.sum(), sites[idx] + centroid, np.linalg.norm(vertices - centroid, axis=1).max()


@pytest.mark.parametrize("periodic", [False, True])
def test_native_geometry_matches_all_half_spaces(periodic):
    require_native()
    rng = np.random.default_rng(19842)
    side = np.array([2.45, 0.9, 3.4])
    sites = rng.random((78, 3)) * side
    bounds = None if periodic else np.array([[0.0, 0.0, 0.0], side])
    native = VoronoiIndex(sites, boxsize=side if periodic else None)._native
    order = rng.permutation(len(sites)).astype(np.intp)
    actual = native.cell_geometry(order, bounds)
    expected = list(zip(*[_reference(sites, i, side, periodic) for i in order], strict=True))
    for observed, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(observed, reference, rtol=2e-12, atol=2e-14)
    volumes, centers, _ = actual
    assert volumes.sum() == pytest.approx(side.prod(), rel=1e-13)
    if not periodic:
        np.testing.assert_allclose(volumes @ centers, side.prod() * side / 2, rtol=1e-13)


def test_native_cell_subsets_repetition_and_unwrapped_periodic_centers():
    require_native()
    side = np.array([10.0, 6.0, 2.0])
    single = VoronoiIndex([[0, 1, 0.5]], boxsize=side)._native
    v, c, r = single.cell_geometry(np.array([0], dtype=np.intp), None)
    np.testing.assert_allclose(v, 120)
    np.testing.assert_allclose(c, [[0, 1, 0.5]], atol=1e-14)
    np.testing.assert_allclose(r, np.sqrt(35))
    native = VoronoiIndex([[0.1, 1, 1], [1.1, 1, 1]], boxsize=side)._native
    # The cell at x=0.1 spans [-4.4, 0.6], so its mean x lies outside the box.
    ids = np.tile(np.array([1, 0, 1], dtype=np.intp), 100)[::-1]
    v, c, r = native.cell_geometry(ids, None)
    np.testing.assert_allclose(v, 60)
    np.testing.assert_allclose(c[:, 0], np.where(ids, 3.1, -1.9))
    np.testing.assert_allclose(c[:, 1:], 1)
    np.testing.assert_allclose(r, np.sqrt(16.25))


def test_native_geometry_thin_slab_and_sites_on_box_walls():
    require_native()
    sites = np.array([[-1e-9, 0.0, 0.0], [0.0, 0.0, 0.0], [3e-9, 0.0, 0.0]])
    bounds = np.array([[-1000, 0, 0], [1000.0, 2, 3]])
    v, c, r = VoronoiIndex(sites)._native.cell_geometry(np.array([1], dtype=np.intp), bounds)
    np.testing.assert_allclose(v, 12e-9, rtol=1e-12)
    np.testing.assert_allclose(c, [[0.5e-9, 1.0, 1.5]], rtol=1e-12)
    np.testing.assert_allclose(r, np.sqrt(3.25))


def test_native_geometry_cubic_lattice_is_translation_invariant():
    require_native()
    sites = np.array(list(product(range(6), repeat=3))) + 0.5
    origin = np.array([1e8, -2e8, 1e6])
    bounds = np.array([origin, origin + 6])
    ids = np.arange(len(sites), dtype=np.intp)
    v, c, r = VoronoiIndex(sites + origin)._native.cell_geometry(ids, bounds)
    np.testing.assert_allclose(v, 1, rtol=1e-13)
    np.testing.assert_array_equal(c - origin, sites)
    np.testing.assert_allclose(r, 0.5 * np.sqrt(3), rtol=1e-13)


def test_native_geometry_checks_ids_and_bounds():
    require_native()
    sites = [[0, 0, 0], [1, 0, 0]]
    native = VoronoiIndex(sites)._native
    bounds = np.array([[0, 0, 0], [1.0, 1, 1]])
    ids = np.array([0], dtype=np.intp)
    for bad in (ids - 1, ids + 2, ids[:, None]):
        with pytest.raises(ValueError):
            native.cell_geometry(bad, bounds)
    for bad in (None, bounds[1], bounds / 2, bounds[::-1], bounds + np.inf, bounds + np.nan):
        with pytest.raises(ValueError):
            native.cell_geometry(ids, bad)
    with pytest.raises(ValueError):
        VoronoiIndex(sites, boxsize=2)._native.cell_geometry(ids, bounds)
    assert [x.shape for x in native.cell_geometry(ids[:0], bounds)] == [(0,), (0, 3), (0,)]
