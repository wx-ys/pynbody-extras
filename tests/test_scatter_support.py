"""The range of cells touched by an SPH kernel is bounded by the slab."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender
from pynbodyext.calculate.bins._sph import scatter as _sph_scatter


@pytest.fixture
def scatter():
    require_native()
    from pynbodyext import _native

    return _native.scatter_pairs


@pytest.mark.parametrize("dims", [2, 3])
@pytest.mark.parametrize("h,width", [(2.0**31, 1.0), (2.0**65, 1.0), (1.0, 1e-310)])
def test_support_spanning_integer_range_covers_only_the_requested_slab(scatter, dims, h, width):
    shape = [5, 7, 3][:dims]
    strides = [int(np.prod(shape[i + 1 :])) for i in range(dims)]
    # The first particle covers every cell. Two distant particles are entirely
    # outside opposite faces, even though their indices also exceed long.
    xyz = np.full((3, dims), 0.5 * width)
    xyz[1:, -1] = [-8 * h, 8 * h]
    hs = np.full(3, h)
    cells, values, weights = scatter(
        xyz,
        hs,
        2 * hs,
        np.array([4.0, 8.0, 16.0]),
        np.full(3, 2.0),
        np.arange(1.0, 5.0),
        dims,
        1.0,
        [0.0] * dims,
        [width] * dims,
        shape,
        strides,
        1,
        4,
        2,
    )
    # Every cell centre lies in the first kernel table interval.
    np.testing.assert_array_equal(cells, np.arange(3 * strides[0]))
    np.testing.assert_array_equal(values, np.full(len(cells), 4.0))
    np.testing.assert_array_equal(weights, np.full(len(cells), 2.0 / h**dims))


def test_partial_overlap_keeps_ordinary_axis_limits_and_kernel_weights(scatter):
    # The x extent is much wider than a long in cells. The other axis
    # spans a few cells, with the support ending exactly on a face.
    h = 2.0**65
    cell, value, weight = scatter(
        np.array([[0.0, h]]),
        np.array([h]),
        np.array([2 * h]),
        np.array([7.0]),
        np.ones(1),
        np.array([4.0, 3.0, 2.0, 1.0]),
        2,
        1.0,
        [0.0, 0.0],
        [1.0, h],
        [3, 5],
        [5, 1],
        0,
        3,
        1,
    )
    np.testing.assert_array_equal(cell, [0, 1, 2, 5, 6, 7, 10, 11, 12])
    np.testing.assert_array_equal(value, np.full(9, 7.0))
    np.testing.assert_array_equal(weight, np.tile([4.0, 4.0, 2.0], 3) / h**2)


def test_unrepresentable_pair_array_is_rejected_before_allocation(scatter):
    # A huge logical image needs no dense allocation to describe its axes.
    side = 2**31 - 1
    h = np.array([2.0**65])
    with pytest.raises(OverflowError, match="pairs"):
        scatter(
            np.zeros((1, 2)),
            h,
            2 * h,
            np.ones(1),
            np.ones(1),
            np.ones(1),
            2,
            1.0,
            [0.0, 0.0],
            [1.0, 1.0],
            [side, side],
            [side, 1],
            0,
            side,
            1,
        )


def test_large_flat_cell_id_uses_the_slab_origin(scatter):
    # Only four cells are visited, so no storage proportional to this grid is needed.
    cells, _, _ = scatter(
        np.array([[100001.0, 100001.0]]),
        np.array([0.4]),
        np.array([0.8]),
        np.ones(1),
        np.ones(1),
        np.ones(1),
        2,
        1.0,
        [0.0, 0.0],
        [1.0, 1.0],
        [150000, 150000],
        [150000, 1],
        50000,
        100002,
        1,
    )
    expected = [(x - 50000) * 150000 + y for x in (100000, 100001) for y in (100000, 100001)]
    np.testing.assert_array_equal(cells, expected)


def test_wide_volume_stride_and_checked_index_bounds(scatter):
    def volume(stride, low=0, high=2):
        return scatter(
            np.array([[1.5, 0.5, 0.5]]),
            np.array([0.2]),
            np.array([0.4]),
            np.ones(1),
            np.ones(1),
            np.ones(1),
            3,
            1.0,
            [0.0] * 3,
            [1.0] * 3,
            [2, 65536, 65536],
            [stride, 65536, 1],
            low,
            high,
            1,
        )

    np.testing.assert_array_equal(volume(2**32)[0], [2**32])
    assert not len(volume(2**32, 1, 1)[0])
    with pytest.raises(OverflowError, match="cell index"):
        volume(2**63 - 1)
    with pytest.raises(ValueError, match="slab"):
        volume(2**32, 1, 3)


@pytest.mark.parametrize("volume", [False, True])
def test_extreme_smoothing_matches_uniform_dispersion_and_numpy(monkeypatch, scatter, volume):
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray(np.full((2, 3), 0.5), "kpc")
    sim["smooth"] = SimArray(np.full(2, 2.0**65), "kpc")
    sim["vz"] = SimArray([-1.0, 5.0], "km s^-1")
    bins = Bin1D("x", 0, 35, 35) @ Bin1D("y", 0, 2, 2)
    if volume:
        bins = bins @ Bin1D("z", 0, 3, 3)
    grid = bins(sim)
    assert _sph_scatter.native_pair_builder() is scatter
    actual = SphRender(grid, wrap=False)["vz.disp"]
    monkeypatch.setattr(_sph_scatter, "native_pair_builder", lambda: None)
    reference = SphRender(grid, wrap=False)["vz.disp"]
    assert actual.units == reference.units == sim["vz"].units
    np.testing.assert_allclose(np.asarray(reference), 3.0, rtol=1e-14)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(reference))
