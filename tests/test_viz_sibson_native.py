"""Check native Sibson geometry, query ordering, ownership and input validation."""

import numpy as np
import pytest
from native_helpers import require_native
from test_viz_sibson import dense, reference

from pynbodyext.util import voronoi
from pynbodyext.util.voronoi import VoronoiIndex


def test_native_periodic_cut_closes_at_the_same_vertex(monkeypatch):
    require_native()
    # With mixed multiply-add contraction the closing vertex of a clipped
    # face could be classified on opposite sides of the same bisector.
    rng = np.random.default_rng(9)
    sites = rng.random((2, 3))
    point = rng.random((1, 3))
    actual = dense(VoronoiIndex(sites, 1.0), point, None)

    # Rebuild both tessellations with SciPy, independent of native clipping.
    monkeypatch.setattr(voronoi, "_native_voronoi", lambda: None)
    expected = reference(VoronoiIndex(sites, 1.0), point, None)
    np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=0)


def test_native_sibson_clips_faces_larger_than_the_inline_buffer():
    require_native()
    # A central query produces a prism with two 24-sided faces. Each old
    # cell takes an equal wedge, including when clipping those large faces.
    n = 24
    angle = np.arange(n) * (2 * np.pi / n)
    sites = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(n)))
    bounds = np.array([[-2.0] * 3, [2.0] * 3])
    weights = dense(VoronoiIndex(sites), np.zeros((1, 3)), bounds)
    np.testing.assert_allclose(weights, 1 / n, atol=5e-12, rtol=0)


def test_native_batched_periodic_sibson_and_reused_index():
    require_native()
    rng = np.random.default_rng(1124)
    side = np.array([0.7, 1.3, 1.9])
    sites = rng.random((96, 3)) * side
    index = VoronoiIndex(sites, side)
    points = rng.random((128, 3)) * side
    points.flags.writeable = False
    expected = reference(index, points[:3], None)
    native = index._native
    matrix = dense(index, points, None)
    np.testing.assert_allclose(matrix[:3], expected, atol=2e-11, rtol=2e-11)
    shifted = dense(index, (points + [3, -2, 1] * side)[::-1], None)
    np.testing.assert_allclose(shifted[::-1], matrix, atol=5e-12, rtol=5e-12)
    assert native is index._native
    off, ids, value = native.sibson_weights(points[::-1], None)
    assert off[-1] == len(ids) == len(value)


def test_native_sibson_validates_geometry():
    require_native()
    native = VoronoiIndex([[0, 0, 0], [1, 0, 0]])._native
    bounds = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    points = np.array([[0.5] * 3])
    for limits in (None, bounds[0], bounds[::-1], bounds / 2, bounds + np.inf):
        with pytest.raises(ValueError):
            native.sibson_weights(points, limits)
    for values in (points[:, :1], points[0], points + np.nan, points + 2):
        with pytest.raises(ValueError):
            native.sibson_weights(values, bounds)
    with pytest.raises(ValueError):
        VoronoiIndex([[0, 0, 0]], 2)._native.sibson_weights(points, bounds)
