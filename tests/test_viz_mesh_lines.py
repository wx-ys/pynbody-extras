"""Check collinear periodic prisms and conservative gridding through viz."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext import viz
from pynbodyext.util.voronoi import VoronoiIndex


def line_data(axis, n=201):
    side = np.roll([0.01, 1.0, 2.0], axis)
    sites = np.tile(side * [0.12, 0.51, 0.97], (n, 1))
    rng = np.random.default_rng(156)
    sites[:, axis] = rng.random(n) * side[axis]
    mass = rng.lognormal(size=n)
    return side, sites, mass


@pytest.mark.parametrize("axis", range(3))
def test_periodic_line_prisms_integrate_and_interpolate(axis):
    side, sites, mass = line_data(axis)
    model = viz.interpolate(viz.VoronoiVolume(sites, mass=mass, boxsize=side), method="dtfe", mass="mass")
    order = sites[:, axis].argsort()
    x = sites[order, axis]
    # Each slab contributes half its volume to each endpoint, regardless
    # of the transverse coordinates or the triangulation of a rectangular face.
    length = np.diff(np.r_[x, x[0] + side[axis]])
    volumes = (length + np.roll(length, 1)) * 0.5 * side.prod() / side[axis]
    np.testing.assert_allclose(np.asarray(model.site_volumes)[order], volumes, rtol=1e-10)
    density = mass[order] / volumes
    points = np.random.default_rng(943).random(sites.shape) * side
    points[:, axis] = (x + length * 0.25) % side[axis]
    expected = 0.75 * density + 0.25 * np.roll(density, -1)
    np.testing.assert_allclose(model.sample(points), expected, rtol=2e-9)
    np.testing.assert_allclose(model.sample(points + side * [-1, 2, 1]), expected, rtol=2e-9)


@pytest.mark.parametrize("method", ["dtfe", "natural_neighbor"])
def test_native_thin_line_conserves_on_shifted_nonuniform_voxels(method):
    require_native()
    side, sites, mass = line_data(0)
    model = viz.interpolate(viz.VoronoiVolume(sites, mass=mass, boxsize=side), method=method, mass="mass")
    edges = tuple(s * np.array([-0.2, -0.015, 0.34, 0.8]) for s in side)
    grid = viz.resample(model, edges=edges, batch_size=7)
    integral = np.einsum("ijk,i,j,k", np.asarray(grid["values"]), *(np.diff(a) for a in edges))
    assert grid.periodic and integral == pytest.approx(mass.sum(), rel=2e-12)


def test_native_on_axis_sibson_has_only_two_neighbors():
    require_native()
    side, sites, _ = line_data(1, 129)
    x = sites[:, 1]
    data = viz.VoronoiVolume(sites, boxsize=side, value=x)
    model = viz.interpolate(data, method="natural_neighbor", field="value")
    points = sites[x.argsort()].copy()
    points[:, 1] = (points[:, 1] + np.roll(points[:, 1], -1)) * 0.5
    np.testing.assert_allclose(model.sample(points[:-1]), points[:-1, 1], atol=1e-14, rtol=0)
    offsets, ids, weights = VoronoiIndex(sites, side)._native.sibson_weights(points[:-1], None)
    np.testing.assert_array_equal(np.diff(offsets), 2)
    order = x.argsort()
    pairs = np.sort(np.column_stack((order[:-1], order[1:])), axis=1)
    np.testing.assert_array_equal(ids.reshape(-1, 2), pairs)
    np.testing.assert_allclose(weights, 0.5, atol=5e-13, rtol=0)


@pytest.mark.slow
def test_native_distant_queries_intersect_every_one_of_16385_slabs():
    require_native()
    side = np.array([0.01, 1.0, 2.0])
    count = 16385
    sites = np.tile(0.5 * side, (count, 1))
    sites[:, 0] = (np.arange(count) + 0.5) * side[0] / count
    field = np.random.default_rng(79).uniform(0.1, 3, count)
    points = np.random.default_rng(698).uniform([0, 0.1, 0.1], [0.01, 0.2, 0.15], (16, 3))
    index = VoronoiIndex(sites, side)
    offsets, ids, weights = index._native.sibson_weights(points, None)
    np.testing.assert_array_equal(np.diff(offsets), count)
    np.testing.assert_array_equal(ids, np.tile(np.arange(count), len(points)))
    assert np.all(weights > 0)
    np.testing.assert_allclose(np.add.reduceat(weights, offsets[:-1]), 1, rtol=2e-12)
    data = viz.VoronoiVolume(sites, boxsize=side, signal=field)
    interpolator = viz.interpolate(data, method="dtfe", field="signal")
    expected = np.interp(points[:, 0], sites[:, 0], field, period=side[0])
    np.testing.assert_allclose(interpolator.sample(points), expected, rtol=1e-9)
    np.testing.assert_allclose(interpolator.sample(points + side * [1, -2, 3]), expected, rtol=1e-9)
