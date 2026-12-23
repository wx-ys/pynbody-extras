"""Check deterministic particle previews against source rows and direct sphere tests."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext import viz


def test_progressive_prefixes_stratify_input_order_and_do_not_own_snapshot():
    xyz = np.repeat(np.eye(3), 12, axis=0)
    index = viz.SpatialIndex(xyz, cells=2, seed=101)
    full = index.sample(1)
    np.testing.assert_array_equal(np.sort(full), np.arange(36))
    assert full.dtype == np.intp
    assert not index.sample(0).size
    for n in (1, 3, 9, 18):
        part = index.sample(n / 36)
        assert len(part) == n
        np.testing.assert_array_equal(part, full[:n])
        counts = np.bincount(part // 12, minlength=3)
        assert counts.max() - counts.min() <= 1
    np.testing.assert_array_equal(viz.SpatialIndex(xyz, cells=2, seed=101).sample(1), full)
    assert not np.array_equal(viz.SpatialIndex(xyz, cells=2, seed=7).sample(1), full)
    full[:] = -1
    xyz[:] = np.nan
    assert np.all(index.sample(1) >= 0)
    np.testing.assert_array_equal(np.sort(index.sphere([1, 0, 0], 0)), np.arange(12))


def test_incremental_particle_preview_recovers_the_full_map_without_mass_rescaling():
    rng = np.random.default_rng(3)
    pos = SimArray(rng.uniform(-2, 2, (100, 3)), "kpc")
    mass = SimArray(rng.lognormal(size=len(pos)), "Msol")
    h = SimArray(rng.uniform(50, 500, len(pos)), "pc")
    index = viz.SpatialIndex(pos, support=2 * h)
    camera = viz.Camera((0, 0, 0), (1, 1, 0), (3, 2), 4, (23, 15))
    expected = viz.particle_preview(camera, pos, mass, smooth=h)
    progressive = np.zeros_like(expected)
    stop = 0
    for fraction in (0.1, 0.3, 1.0):
        rows = index.sample(fraction)[stop:]
        progressive += viz.particle_preview(camera, pos[rows], mass[rows], smooth=h[rows])
        stop += len(rows)
    np.testing.assert_allclose(progressive, expected, rtol=1e-13)


@pytest.mark.parametrize("period", [None, 10.0, [7, 10, 13]])
def test_sphere_matches_brute_force_with_smoothing_units_and_periodic_wrap(period):
    rng = np.random.default_rng(12)
    pos = rng.uniform(-20, 20, (530, 3))
    support = rng.uniform(0.0, 1.0, len(pos))
    support[0] = 100.0
    box = None if period is None else SimArray(np.array(period) * 1000, "pc")
    index = viz.SpatialIndex(SimArray(pos * 1000, "pc"), boxsize=box, support=SimArray(support * 1000, "pc"), cells=8)
    for center in ((0, 1, 2), (-31, 17, -19), (8, 0, 0)):
        offsets = pos - center
        if period is not None:
            offsets -= np.rint(offsets / period) * period
        expected = np.flatnonzero(np.linalg.norm(offsets, axis=1) <= 2 + support)
        actual = index.sphere(SimArray(center, "kpc"), "2000 pc")
        np.testing.assert_array_equal(np.sort(actual), expected)
        partial = index.sphere(center, 2, fraction=0.5)
        np.testing.assert_array_equal(partial, actual[: (len(actual) + 1) // 2])


def test_boundary_spheres_single_cell_empty_input_and_sparse_high_resolution():
    pos = np.array([[0.0, 0, 0], [9.0, 0, 0], [7.0, 0, 0], [2.0, 0, 0]])
    for cells in (1, 10000):
        index = viz.SpatialIndex(pos, cells=cells, boxsize="10 kpc", support="1 kpc")
        np.testing.assert_array_equal(np.sort(index.sphere([0.0, 0, 0], 1)), [0, 1, 3])
        assert not index.sphere([5, 5, 5], 0.1).size
        np.testing.assert_array_equal(np.sort(index.sphere([10, 10, 10], 200)), np.arange(4))
    empty = viz.SpatialIndex(np.empty((0, 3)))
    assert not empty.sample(0.5).size and not empty.sphere([0, 0, 0], 0).size


@pytest.mark.parametrize(
    "options",
    [
        {"boxsize": [1, 0, 1]},
        {"support": -1},
        {"support": [1, 2]},
        {"support": np.inf},
        {"cells": 0},
        {"cells": True},
        {"cells": 1.0},
        {"seed": -1},
        {"seed": True},
    ],
)
def test_bad_index_settings(options):
    with pytest.raises(ValueError):
        viz.SpatialIndex([[0, 0, 0]], **options)


def test_invalid_input_points_and_selection():
    for xyz in ([[np.inf, 0, 0]], [1, 2, 3], [[1, 2]], np.ma.masked_all((4, 3))):
        with pytest.raises(ValueError):
            viz.SpatialIndex(xyz)
    index = viz.SpatialIndex([[0, 0, 0]])
    for fraction in (-1, 2, np.nan, False, [0.1], "1"):
        with pytest.raises(ValueError):
            index.sample(fraction)
    for center, radius in (([1, 2], 0), ([0, 0, 0], -1), ([0, 0, 0], np.nan)):
        with pytest.raises(ValueError):
            index.sphere(center, radius)
