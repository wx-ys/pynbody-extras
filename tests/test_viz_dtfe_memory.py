"""Bound periodic Qhull work and retain exact star volumes across tile faces."""

from itertools import product

import numpy as np
import pytest

from pynbodyext.imaging.volume import _dtfe
from pynbodyext.util.voronoi import VoronoiIndex


def _samples(mesh, points, values):
    offsets, ids, weights = mesh.weights(points)
    assert np.all(np.diff(offsets) > 0)
    return np.add.reduceat(values[ids] * weights, offsets[:-1])


@pytest.fixture
def qhull_inputs(monkeypatch):
    """Record input vertex counts before Qhull allocates its work arrays."""
    inputs = []
    original = _dtfe.Delaunay

    def measured(points):
        inputs.append(len(points))
        return original(points)

    monkeypatch.setattr(_dtfe, "Delaunay", measured)
    return inputs


def test_periodic_qhull_peak_is_local(monkeypatch, qhull_inputs):
    """Force many small cores without allocating a large grid in the test suite."""
    monkeypatch.setattr(_dtfe, "_BLOCK_SIZE", 128)
    rng = np.random.default_rng(9519)
    sites = rng.random((4096, 3))
    mesh = _dtfe.DelaunayMesh(VoronoiIndex(sites, 1.0))
    assert len(qhull_inputs) > 1
    assert max(qhull_inputs) < len(sites)
    np.testing.assert_allclose(mesh.volumes.sum(), 1.0, rtol=2e-13)


def test_thin_periodic_disk_adds_only_missing_images(monkeypatch, qhull_inputs):
    rng = np.random.default_rng(1231)
    sites = rng.random((700, 3)) * [1, 1, 0.01]
    monkeypatch.setattr(_dtfe, "_BLOCK_SIZE", 350)
    mesh = _dtfe.DelaunayMesh(VoronoiIndex(sites, 1.0))
    np.testing.assert_allclose(mesh.volumes.sum(), 1.0, rtol=2e-13)
    assert max(qhull_inputs) < 4 * len(sites)


def test_sparse_outliers_do_not_force_full_dense_copies(monkeypatch, qhull_inputs):
    rng = np.random.default_rng(39192)
    sites = rng.random((1024, 3))
    sites[:730] *= 0.02
    monkeypatch.setattr(_dtfe, "_BLOCK_SIZE", 512)
    mesh = _dtfe.DelaunayMesh(VoronoiIndex(sites, 1.0))
    np.testing.assert_allclose(mesh.volumes.sum(), 1.0, rtol=2e-13)
    assert max(qhull_inputs) < 4 * len(sites)


@pytest.mark.parametrize("layout", ["irregular", "lattice", "clustered"])
def test_tiled_stars_match_whole_box(monkeypatch, layout):
    rng = np.random.default_rng(52131)
    side = np.array([1.5, 0.75, 2.0])
    sites = rng.random((220, 3))
    if layout == "lattice":
        sites = (np.array(list(product(range(5), repeat=3))) + 0.25) / 5
    if layout == "clustered":
        sites[:190] *= 0.12
    sites *= side
    index = VoronoiIndex(sites, side)
    field = rng.normal(size=len(sites))
    targets = np.vstack((rng.random((240, 3)) * side, sites, np.zeros(3)))
    reference = _dtfe.DelaunayMesh(index)
    monkeypatch.setattr(_dtfe, "_BLOCK_SIZE", 30)
    tiled = _dtfe.DelaunayMesh(index)
    np.testing.assert_allclose(tiled.volumes, reference.volumes, rtol=1e-11)
    np.testing.assert_allclose(_samples(tiled, targets, field), _samples(reference, targets, field), atol=2e-11)
    np.testing.assert_allclose(
        _samples(tiled, targets + [3.0, -0.75, 2.0], field), _samples(reference, targets, field), atol=2e-11
    )


def test_compact_periodic_dispatch_uses_normalized_uint32_keys(monkeypatch):
    """The native constructor receives one physical site array and compact corner keys."""
    rng = np.random.default_rng(1093)
    side = np.array([1.5, 2.0, 4.0])
    sites = rng.random((80, 3)) * side
    inputs = []

    class Locator:
        def __init__(self, coordinates, period, keys):
            np.testing.assert_allclose(coordinates, sites / side.max())
            np.testing.assert_allclose(period, side / side.max())
            assert keys.dtype == np.uint32 and keys.shape[1] == 4 and keys.flags.c_contiguous
            assert np.all(keys < 8 * len(sites))
            inputs.append(len(keys))
            self.volumes = np.full(len(sites), np.prod(period) / len(sites))

        def locate(self, points):
            return np.tile(np.array([2, 0, 1, 3], dtype=np.intp), (len(points), 1)), np.tile(
                [0.75, 0.25, 0.0, 0.0], (len(points), 1)
            )

    monkeypatch.setattr(_dtfe, "_volume_kernel", lambda name: Locator if name == "PeriodicDelaunayLocator" else None)
    mesh = _dtfe.DelaunayMesh(VoronoiIndex(sites, side))
    assert len(inputs) == 1
    np.testing.assert_allclose(mesh.volumes.sum(), side.prod())
    np.testing.assert_array_equal(mesh.weights(np.zeros((1, 3)))[1], [2, 0])


def test_normalization_rounding_at_open_upper_boundary():
    # Dividing by three rounds the last interior x coordinate onto the box wall.
    side = np.array([0.25, 1.0, 3.0])
    sites = np.random.default_rng(319).random((32, 3)) * side
    sites[0, 0] = np.nextafter(side[0], 0)
    mesh = _dtfe.DelaunayMesh(VoronoiIndex(sites, side))
    np.testing.assert_allclose(mesh.volumes.sum(), side.prod(), rtol=1e-12)
    np.testing.assert_allclose(_samples(mesh, sites, np.arange(len(sites))), np.arange(len(sites)), atol=1e-11)


@pytest.mark.parametrize("width", [2e-6, 0.0])
def test_dense_interior_star_uses_local_precision(monkeypatch, width):
    # Exercise both a closed seed and one that needs neighboring sites.
    # Whole-period anchors can corrupt distances within a dense zoom region.
    rng = np.random.default_rng(4081)
    box = np.ones(3)
    center = np.array([0.38, 0.43, 0.48])
    cloud = rng.uniform(-1, 1, (1600, 3))
    core = np.flatnonzero(np.max(np.abs(cloud), axis=1) < 0.5).astype(np.uint32)
    sites = center + cloud * 1e-6
    index = VoronoiIndex(sites, box)
    spans = []
    original = _dtfe.Delaunay

    def inspect(points):
        spans.append(np.ptp(points, axis=0).max())
        return original(points)

    monkeypatch.setattr(_dtfe, "Delaunay", inspect)
    result = _dtfe._stars(index, sites, box, core, np.full(3, width), 0.0, refine=True)
    assert result is not None
    assert max(spans) <= 1.01
    inside, across = result
    keys = np.vstack([inside, across[:, :16].copy().view(np.uint32)])
    assert keys.max() < len(sites)
    reference = original(cloud).simplices
    expected = reference[np.any(np.isin(reference, core), axis=1)]
    assert {tuple(row) for row in keys} == {tuple(sorted(row)) for row in expected}
