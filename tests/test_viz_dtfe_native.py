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

    from pynbodyext.plot.volume import _dtfe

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
