"""Boundary decisions and allocation contracts for ordinary bin membership."""

import numpy as np
import pytest

from pynbodyext.calculate import Bin1D, BinAxis
from pynbodyext.calculate.bins.executor import BinExecutor


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("edges", [[-1.25, 1.1], [-1.0, -0.0, 0.375, 1.1, 4.0]])
def test_contiguous_assignment_preserves_edge_precision(edges, dtype, closed):
    bounds = np.array(edges, dtype=np.float64)
    axis = BinAxis("x", "x", bounds[:-1], bounds[1:], include_rightmost=closed)
    near = bounds.astype(dtype)
    values = np.concatenate(
        (
            near,
            np.nextafter(near, -np.inf),
            np.nextafter(near, np.inf),
            np.asarray([-np.inf, np.nan, np.inf], dtype=dtype),
        )
    )[::-1]
    values.flags.writeable = False
    expected = np.full(len(values), -1)
    for i, (left, right) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
        keep = (values >= left) & (values < right)
        if closed and i == len(bounds) - 2:
            keep |= values == right
        expected[keep] = i
    indices, valid = axis.assign(values)
    np.testing.assert_array_equal(indices, expected)
    np.testing.assert_array_equal(valid, expected >= 0)


@pytest.mark.parametrize("all_inside", [False, True])
def test_csr_flattens_original_axis_indices_in_stable_order(monkeypatch, all_inside):
    axis = BinAxis("x", "x", np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    other = BinAxis("y", "y", np.array([0.0, 2.0]), np.array([1.0, 3.0]))
    x = np.array([1.0, 0.0, 0.0, 1.5, 2.0, 0.0, 0.0, 0.0])
    y = np.array([2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 0.0])
    if not all_inside:
        x[1] = np.nan
        y[3] = 1.5
    assigned = []
    original_assign = BinAxis.assign
    flatten = np.ravel_multi_index

    def capture(self, values):
        indices, valid = original_assign(self, values)
        assigned.append(indices)
        return indices, valid

    def checked(indices, *args, **kwargs):
        assert all(np.shares_memory(a, b) for a, b in zip(assigned, indices, strict=True))
        return flatten(indices, *args, **kwargs)

    monkeypatch.setattr(BinAxis, "assign", capture)
    monkeypatch.setattr(np, "ravel_multi_index", checked)
    executor = BinExecutor(Bin1D("x", 0, 2, 2) @ Bin1D("y", 0, 3, 2))
    result = executor.assign_particles((axis, other), (x, y), len(x))
    expected = np.array([3, 0, 1, 3, 2, 0, 1, 0])
    if not all_inside:
        expected[[1, 3]] = -1
    rows = [np.flatnonzero(expected == i) for i in range(4)]
    np.testing.assert_array_equal(result.particle_bin, expected)
    np.testing.assert_array_equal(result.valid_mask, expected >= 0)
    np.testing.assert_array_equal(result.bin_data, np.concatenate(rows))
    np.testing.assert_array_equal(result.bin_indptr, np.cumsum([0, *map(len, rows)]))


def test_exact_integer_edges_and_empty_membership():
    base = 2**53
    bounds = np.array([base, base + 1, base + 2], dtype=np.uint64)
    axis = BinAxis("x", "x", bounds[:-1], bounds[1:])
    np.testing.assert_array_equal(axis.assign(bounds)[0], [0, 1, 1])
    executor = BinExecutor(Bin1D("x", edges=bounds))
    for x in (np.empty(0, dtype=np.uint64), np.array([0, base - 1], dtype=np.uint64)):
        result = executor.assign_particles((axis,), (x,), len(x))
        np.testing.assert_array_equal(result.particle_bin, np.full(len(x), -1))
        np.testing.assert_array_equal(result.bin_indptr, [0, 0, 0])
        assert not result.valid_mask.any() and not result.bin_data.size
