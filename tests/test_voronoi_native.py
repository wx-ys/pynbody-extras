"""Native nearest-site rays against the SciPy bisector implementation."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.util import voronoi


def _compare(index, start, end):
    assert index._native is not None
    native = index._native.trace(start, end)
    assert native is not None
    ids, lengths, offsets, distance = native
    (expected_ids,), expected_lengths, expected_offsets, expected_distances = index._trace_python(start, end)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(offsets, expected_offsets)
    np.testing.assert_allclose(lengths, expected_lengths, rtol=2e-11, atol=2e-13)
    np.testing.assert_allclose(distance, expected_distances, rtol=1e-14)
    np.testing.assert_allclose(np.add.reduceat(lengths, offsets[:-1]), distance, rtol=1e-13)
    assert np.all(lengths > 0)


@pytest.mark.parametrize("periodic", [True, False])
def test_native_irregular_batched_rays_and_shared_tree(periodic, monkeypatch):
    require_native()
    rng = np.random.default_rng(2204)
    size = np.array([2.1, 1.3, 4.5])
    sites = rng.random((503, 3)) * size
    index = voronoi.VoronoiIndex(sites, size if periodic else None)
    native = index._native
    tree = index.tree
    ray = rng.uniform(-0.7, 1.8, (310, 2, 3)) * size
    ray.flags.writeable = False
    start, end = ray[::-1, 0], ray[::-1, 1]
    _compare(index, start, end)
    sites[:] = 0
    _compare(index, end, start)

    def unexpected(*args):
        pytest.fail("An ordinary finite batch should not need Python replay.")

    monkeypatch.setattr(index, "_trace_python", unexpected)
    (ids,), lengths, offsets, _ = index.trace(start, end)
    assert len(offsets) == len(ray) + 1 and len(ids) == len(lengths) == offsets[-1]
    assert native is index._native and tree is index.tree


def test_native_narrow_cells_periodic_images_and_owned_positions():
    require_native()
    positions = np.zeros((5, 3))
    positions[:, 0] = [-1, -1e-7, 0, 1e-7, 1]
    index = voronoi.VoronoiIndex(positions)
    _compare(index, positions[[0]], positions[[-1]])
    sites = np.array([[0, 0, 0], [1, 0, 0]], dtype=float)
    order = np.arange(2, dtype=np.intp)[::-1]
    side = np.full(3, 2.0)
    native = voronoi._native_voronoi()(sites, order, side)
    sites[:] = 500
    order[:] = 1
    side[:] = 0
    ids, lengths, offsets, distance = native.trace(np.zeros((1, 3)), np.array([[4.0, 0, 0]]))
    np.testing.assert_array_equal(ids, [0, 1, 0, 1, 0])
    np.testing.assert_allclose(lengths, [0.5, 1, 1, 1, 0.5])
    np.testing.assert_array_equal(offsets, [0, 5])
    np.testing.assert_array_equal(distance, [4])


def test_native_endpoint_ties_replay_scipy_convention():
    require_native()
    index = voronoi.VoronoiIndex([[-1, 0, 0], [1, 0, 0]])
    start, end = np.zeros((1, 3)), np.array([[0.0, 1, 1]])
    assert index._native.trace(start, end) is None
    (ids,), lengths, _, _ = index.trace(start, end)
    np.testing.assert_array_equal(ids, index.tree.query(start)[1])
    np.testing.assert_allclose(lengths, np.sqrt(2))


def test_native_keeps_image_boundaries_for_a_single_periodic_site():
    require_native()
    index = voronoi.VoronoiIndex([[0, 0, 0]], boxsize=2)
    start, end = np.zeros((1, 3)), np.array([[4.0, 0, 0]])
    ids, lengths, offsets, distance = index._native.trace(start, end)
    np.testing.assert_array_equal(ids, [0, 0, 0])
    np.testing.assert_allclose(lengths, [1, 2, 1])
    np.testing.assert_array_equal(offsets, [0, 3])
    np.testing.assert_array_equal(distance, [4])


def test_native_shared_index_concurrent_reads():
    require_native()
    rng = np.random.default_rng(143)
    index = voronoi.VoronoiIndex(rng.random((501, 3)))
    rays = rng.random((4, 2, 64, 3))
    reference = [index.trace(a, b) for a, b in rays]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda pair: index.trace(*pair), rays))
    for a, b in zip(reference, results, strict=True):
        for part, expected in zip(a, b, strict=True):
            np.testing.assert_array_equal(part, expected)


def test_native_checks_buffers_before_traversal():
    require_native()
    factory = voronoi._native_voronoi()
    sites = np.array([[0.0, 0, 0], [0.9, 0.2, 0.5]])
    order = np.arange(2, dtype=np.intp)
    for bad in (order[:1], order + 1, order - 1, order * 0):
        with pytest.raises(ValueError):
            factory(sites, bad, None)
    for bad in (sites[:, :2], sites + np.inf, sites + np.nan):
        with pytest.raises(ValueError):
            factory(bad, order, None)
    for bad in (np.ones(2), np.full(3, np.inf), np.zeros(3), np.full(3, 0.2)):
        with pytest.raises(ValueError):
            factory(sites, order, bad)
    native = factory(sites, order, np.ones(3))
    for bad in (sites[:1], sites[:, :2], sites, sites + np.inf, sites + 1.1e6):
        with pytest.raises(ValueError):
            native.trace(sites, bad)
    ids, lengths, offsets, distance = native.trace(sites[:0], sites[:0])
    assert not ids.size and not lengths.size and not distance.size
    np.testing.assert_array_equal(offsets, [0])


def test_missing_native_index_preserves_scipy(monkeypatch):
    monkeypatch.setattr("pynbodyext._native", object(), raising=False)
    index = voronoi.VoronoiIndex([[1, 0, 0], [3, 0, 0]])
    assert index._native is None
    (ids,), lengths, offsets, _ = index.trace(np.zeros((1, 3)), np.array([[4.0, 0, 0]]))
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_allclose(lengths, [2, 2])
    np.testing.assert_array_equal(offsets, [0, 2])
