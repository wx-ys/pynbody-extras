"""Keep central moments and weighted percentiles independent of bulk offsets."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext import viz
from pynbodyext.calculate.bins.statistics import bucketed_weighted_percentiles, weighted_percentiles
from pynbodyext.kernels import grid_rays
from pynbodyext.properties import LeafGrid, grid_ray, leaf_ray
from pynbodyext.util import rays


def _grid():
    return viz.grid(
        {"v": SimArray([[[1e16, 1e16 + 2]]], "km s^-1"), "w": SimArray([[[1.0, 3.0]]], "Msol")},
        edges=([0, 1], [0, 1], [0, 1, 2]),
    )


def _leaves(grid):
    gas = pynbody.new(gas=2)
    gas["pos"] = SimArray([[0.5, 0.5, 0.5], [0.5, 0.5, 1.5]], "kpc")
    gas["mass"] = SimArray([1.0, 3.0], "Msol")
    tree = dict(LeafGrid([0] * 3, [2] * 3, min_depth=1, max_depth=1, max_particles=1)(gas))
    ix = (np.asarray(tree["center"])[:, 2] > 1).astype(int)
    tree.update({k: grid[k][0, 0, ix] for k in ("v", "w")})
    return tree


@pytest.mark.parametrize(("weight", "expected"), [(None, 1.0), ("w", 0.75)])
def test_centered_grid_and_leaf_rays(weight, expected):
    grid = _grid()
    tree = _leaves(grid)
    for trace, source in ((grid_ray, grid), (leaf_ray, tree)):
        ray = trace(source, [0.5, 0.5, 0], [0.5, 0.5, 2], field="v", weight_field=weight)
        assert ray["variance"].in_units("km^2 s^-2") == pytest.approx(expected)


@pytest.mark.parametrize("trace", [grid_ray, leaf_ray])
def test_missing_weight_affects_only_weighted_ray_statistics(trace):
    grid = viz.grid(
        {"v": np.array([[[1.0, 3.0]]]), "w": np.array([[[1.0, -np.inf]]])}, edges=([0, 1], [0, 1], [0, 1, 2])
    )
    source = grid if trace is grid_ray else _leaves(grid)
    endpoints = ([0.5, 0.5, 0], [0.5, 0.5, 2])
    ray = trace(source, *endpoints, field="v", weight_field="w")
    cam = viz.Camera((0.5, 0.5, 1), (0, 0, 1), 0.5, 2, 1)
    image = grid.project(cam, field="v", statistic="mean", weight_field="w")
    assert ray["mean"].item() == image.data.item() == 1
    assert ray["weight_integral"].item() == 1
    assert ray["integral"].item() == 4
    assert ray["coverage"].item() == 1
    invalid = dict(source, w=np.where(source["w"] > 0, -1, -np.inf))
    with pytest.raises(ValueError, match="nonnegative"):
        trace(invalid, *endpoints, field="v", weight_field="w")


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize(("weight", "expected"), [(None, 1.0), ("w", 0.75)])
def test_centered_variance_direct_shared_and_native(native, weight, expected, monkeypatch):
    grid = _grid()
    cam = viz.Camera((0.5, 0.5, 1), (0, 0, 1), 0.5, 2, 1)
    if native:
        require_native()
        src, data, w = grid_rays._sources(grid, "v", weight)
        batch = grid_rays._project_rays(src, data, w, *cam.rays())
        assert batch is not None
        np.testing.assert_allclose(batch["variance"], expected)
    else:
        monkeypatch.setattr(rays, "_native_projection", lambda: None)
    direct = grid.project(cam, field="v", statistic="variance", weight_field=weight)
    shared = viz.view(cam).std("v", weight=weight).variance("v", weight=weight).apply(grid)
    np.testing.assert_allclose(direct.data, expected)
    np.testing.assert_allclose(direct.data, shared.image("v_variance").data)
    np.testing.assert_allclose(direct.data, shared.image("v_std").data ** 2)


@pytest.mark.parametrize("p", [0, 16, 50, 84.5, 100])
def test_weighted_percentile_segments_are_independent(p):
    values = np.array([1, 2, 5, 3, 4, 2, 9, 1, 7, 2, 4, 3])
    weights = np.array([1e30, 1e30, 1, 1, 1, 9, 0, 1e-50, 2e-50, 3e-50, 4e-50, 1e-50])
    sizes = np.array([2, 0, 3, 1, 1, 5, 0])
    bounds = np.r_[0, sizes.cumsum()]
    actual = weighted_percentiles(values, weights, p, segments=sizes)
    expected = [
        weighted_percentiles(values[a:b], weights[a:b], p) for a, b in zip(bounds[:-1], bounds[1:], strict=True)
    ]
    np.testing.assert_array_equal(actual, expected)
    assert actual[2] == pytest.approx(3 + p / 50)
    rows = np.array([[1, 2, 3], [4, 5, 6]])
    w = np.array([[1e30] * 3, [1.0] * 3])
    np.testing.assert_allclose(weighted_percentiles(rows, w, p), [1 + p / 50, 4 + p / 50])


def test_nonfinite_weights_have_no_percentile_support():
    x = [1, 2, 3, 4, 5]
    w = [1, np.inf, 1, np.nan, np.inf]
    sorted_result = weighted_percentiles(x, w, 50, segments=[3, 2])
    bucketed = bucketed_weighted_percentiles(x, w, 50, samples=2, sample_of=[0, 0, 0, 1, 1])
    np.testing.assert_allclose(sorted_result, [2, np.nan])
    np.testing.assert_allclose(bucketed, [2, np.nan])
