"""Validate raw DTFE location inputs and check parity with the fallback."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.util.voronoi import VoronoiIndex


def test_locator_validation_and_boundaries():
    require_native()
    from pynbodyext import _native as native

    tetra = np.eye(4, 3)[None].copy()
    locator = native.DelaunayLocator(tetra)
    tetra.fill(0)
    points = np.array([[0.1, 0.2, 0.3], [0.6, 0.6, 0]])
    rows, weights = locator.locate(points)
    np.testing.assert_array_equal(rows, [0, -1])
    np.testing.assert_allclose(weights, [[0.1, 0.2, 0.3, 0.4], [0] * 4])
    many = np.tile(points, (2300, 1))
    batch_ids, batch_weights = locator.locate(many)
    np.testing.assert_array_equal(batch_ids, np.tile(rows, 2300))
    np.testing.assert_allclose(batch_weights, np.tile(weights, (2300, 1)))
    unaligned = np.ndarray((2, 3), dtype=float, buffer=bytearray(49), offset=1)
    for bad in (tetra, tetra[:, :3], np.full_like(tetra, np.inf), tetra[0]):
        with pytest.raises(ValueError):
            native.DelaunayLocator(bad)
    for bad in (points[0], points[:, :2].copy(), np.full_like(points, np.nan), unaligned):
        with pytest.raises(ValueError):
            locator.locate(bad)


def test_optional_locator_numerical_parity(monkeypatch):
    require_native()
    from test_viz_dtfe import dense

    from pynbodyext.imaging.volume import _dtfe

    rng = np.random.default_rng(904)
    sites = rng.random((50, 3))
    index = VoronoiIndex(sites, 1.0)
    queries = np.vstack([sites, rng.random((150, 3))])
    mesh = _dtfe.DelaunayMesh(index)
    actual = dense(mesh, queries)
    monkeypatch.setattr(_dtfe, "_volume_kernel", lambda name: None)
    reference = _dtfe.DelaunayMesh(index)
    np.testing.assert_allclose(mesh.volumes, reference.volumes, rtol=3e-13)
    np.testing.assert_allclose(actual, dense(reference, queries), atol=1e-12)


def test_compact_periodic_locator_integrates_once_and_owns_corners():
    require_native()
    from pynbodyext import _native as native

    # One canonical simplex spans x=1. Its translated copy contributes to
    # sampling at the left edge, with no extra contribution to the volume.
    sites = np.array([[0.85, 0, 0], [0.15, 0, 0], [0.85, 0.6, 0], [0.85, 0, 0.5]])
    side = np.array([1.0, 0.8, 0.9])
    keys = np.array([[0, 2, 3, 4 * len(sites) + 1]], dtype=np.uint32)
    locator = native.PeriodicDelaunayLocator(sites, side, keys)
    sites.fill(0)
    keys.fill(0)
    side.fill(0)
    np.testing.assert_allclose(locator.volumes, np.full(4, 0.3 * 0.6 * 0.5 / 24))
    points = np.array([[0.925, 0.15, 0.125], [0.075, 0, 0], [0.5, 0.3, 0.1]])
    ids, w = locator.locate(np.tile(points, (2000, 1)))
    assert ids.dtype == np.intp and w.dtype == np.float64
    np.testing.assert_array_equal(ids, np.tile([[0, 2, 3, 1]] * 2 + [[-1] * 4], (2000, 1)))
    np.testing.assert_allclose(w, np.tile([[0.25] * 4, [0.25, 0, 0, 0.75], [0] * 4], (2000, 1)))
    assert locator.locate(np.empty((0, 3)))[0].shape == (0, 4)
    with pytest.raises(ValueError):
        locator.locate(np.full((1, 3), np.inf))


def test_compact_periodic_locator_checks_packed_codes_and_geometry():
    require_native()
    from pynbodyext import _native as native

    make = native.PeriodicDelaunayLocator
    sites = np.zeros((1, 3))
    side = np.ones(3)
    keys = np.array([[0, 1, 2, 4]], dtype=np.uint32)
    np.testing.assert_allclose(make(sites, side, keys).volumes, [1 / 6])
    unaligned = np.ndarray((1, 4), dtype=np.uint32, buffer=bytearray(17), offset=1)
    unaligned[:] = keys
    for bad in (keys[:, :3], keys[:0], keys * 2, keys * 0, unaligned):
        with pytest.raises(ValueError):
            make(sites, side, bad)
    for bad in (side[1:], -side, side * np.nan):
        with pytest.raises(ValueError):
            make(sites, bad, keys)
    for bad in (sites[:0], sites - 1, sites + 2, sites + np.nan):
        with pytest.raises(ValueError):
            make(bad, side, keys)
    with pytest.raises(TypeError):
        make(sites, side, keys.astype(np.int64))
