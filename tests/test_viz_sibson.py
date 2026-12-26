"""Check cell-overlap natural neighbors on bounded and periodic meshes."""

from itertools import product

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from pynbodyext.imaging.volume.cells import _geometry
from pynbodyext.util.voronoi import VoronoiIndex


def dense(index, points, bounds):
    from pynbodyext.imaging.volume._sibson import weights

    offsets, ids, values = weights(index, np.asarray(points, dtype=float), bounds)
    assert ids.dtype == offsets.dtype == np.intp
    assert offsets[0] == 0 and offsets[-1] == len(ids) == len(values)
    assert (np.diff(offsets) > 0).all()
    assert (values > 0).all()
    result = csr_matrix((values, ids, offsets), shape=(len(points), len(index.sites)))
    assert result.has_canonical_format
    matrix = result.toarray()
    np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-14, rtol=0)
    return matrix


def reference(index, points, bounds):
    # Independently re-tessellate after each insertion and compare volumes.
    def volumes(mesh):
        return np.asarray(_geometry(mesh, bounds, np.arange(len(mesh.sites), dtype=np.intp)).volumes)

    before = volumes(index)
    expected = []
    for point in points:
        augmented = VoronoiIndex(np.vstack((index.sites, point)), index.side)
        after = volumes(augmented)
        expected.append((before - after[:-1]) / after[-1])
    return np.asarray(expected)


@pytest.mark.parametrize("periodic", [True, False])
def test_weights_match_insertion_volume_loss(periodic, monkeypatch):
    side = np.array([0.75, 1.2, 2.4])
    box = None if periodic else np.array([[0, 0, 0], side])
    rng = np.random.default_rng(8062)
    index = VoronoiIndex(rng.random((14, 3)) * side, side if periodic else None)
    points = rng.random((6, 3)) * side
    expected = reference(index, points, box)
    np.testing.assert_allclose(dense(index, points, box), expected, atol=5e-12, rtol=5e-12)
    monkeypatch.setattr(index, "_native", None)
    np.testing.assert_allclose(dense(index, points, box), expected, atol=5e-12, rtol=5e-12)


def test_interior_linear_precision_and_exact_sites():
    sites = np.array(list(product([0.0, 1.0], repeat=3)))
    index = VoronoiIndex(sites)
    box = np.array([[-3.0] * 3, [4.0] * 3])
    points = np.array([[0.5] * 3, [0.2, 0.35, 0.7]])
    samples = dense(index, points, box)
    np.testing.assert_allclose(samples @ sites, points, atol=1e-12, rtol=0)
    np.testing.assert_allclose(samples[0], 1 / 8)
    np.testing.assert_array_equal(dense(index, sites, box), np.eye(8))
    assert dense(index, np.empty((0, 3)), box).shape == (0, 8)


def test_walls_and_periodic_images_with_two_generators():
    positions = np.array([[0.25, 0.5, 0.5], [0.75, 0.5, 0.5]])
    points = np.array([[0, 0.5, 0.5], [0.375, 0.5, 0.5], [0.75, 0.5, 0.5], [1, 0.5, 0.5]])
    bounds = np.array([[0.0] * 3, [1.0] * 3])
    expected = np.array([[1.0, 0], [0.75, 0.25], [0, 1], [0, 1]])
    np.testing.assert_allclose(dense(VoronoiIndex(positions), points, bounds), expected, atol=1e-13)
    expected[[0, 3]] = 0.5
    index = VoronoiIndex(positions, [1, 2, 3])
    for shift in ([0, 0, 0], [3, -2, 6]):
        np.testing.assert_allclose(dense(index, points + shift, None), expected, atol=1e-13)
        np.testing.assert_array_equal(dense(VoronoiIndex(positions[:1], 1), points + shift, None), np.ones((4, 1)))


def test_invalid_geometry_and_query_points():
    index = VoronoiIndex([[0.5] * 3])
    bounds = np.array([[0.0] * 3, [1.0] * 3])
    for points in ([[2] * 3], [[np.nan] * 3], [[0, 1]], [1, 2, 3]):
        with pytest.raises(ValueError):
            dense(index, points, bounds)
    with pytest.raises(ValueError):
        dense(index, [[0] * 3], None)
    with pytest.raises(ValueError):
        dense(VoronoiIndex(index.sites, 1), [[0] * 3], bounds)


def test_periodic_translation_of_decimal_site_preserves_exact_interpolation(monkeypatch):
    side = np.array([0.91, 1.28, 2.91])
    sites = np.random.default_rng(204).random((7, 3)) * side
    index = VoronoiIndex(sites, side)
    points = sites + [3, -4, 2] * side
    # Modulo after translation need not reproduce a site bit-for-bit.
    # Even a tiny spurious neighbor gives an undefined sample for a masked field.
    np.testing.assert_array_equal(dense(index, points, None), np.eye(len(sites)))
    monkeypatch.setattr(index, "_native", None)
    np.testing.assert_array_equal(dense(index, points, None), np.eye(len(sites)))


@pytest.mark.parametrize("periodic", [True, False])
def test_thin_disk_and_domain_corners_match_recomputed_volumes(periodic):
    rng = np.random.default_rng(8701)
    sites = rng.random((9, 3))
    sites[:, 2] = 0.5 + 1e-10 * sites[:, 2]
    side = np.array([1.0, 1.1, 1.5])
    bounds = None if periodic else np.array([[0, 0, 0], side])
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.4, 0.5], side])
    index = VoronoiIndex(sites, side if periodic else None)
    np.testing.assert_allclose(dense(index, points, bounds), reference(index, points, bounds), atol=1e-11)
