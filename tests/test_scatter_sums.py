"""Native centre-sampled totals must agree with ordered pairs and NumPy reduction."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.calculate.bins.sph_render import _Column


@pytest.fixture
def native():
    require_native()
    from pynbodyext import _native

    return _native


def _inputs(rows=4):
    return {
        "position": np.full((rows, 2), 0.5),
        "smoothing": np.ones(rows),
        "support": np.full(rows, 2.0),
        "values": [np.ones(rows)],
        "extras": [np.ones(rows)],
        "table": np.ones(1),
        "h_power": 2,
        "measure": 1.0,
        "origins": [0.0, 0.0],
        "widths": [1.0, 1.0],
        "counts": [3, 7],
        "strides": [7, 1],
        "low_row": 0,
        "high_row": 3,
    }


def _pairs_then_bincount(native, *, values, extras, **geometry):
    """One field travels with each pair. Shared pairs carry particle IDs instead."""
    rows = len(geometry["position"])
    size = (geometry["high_row"] - geometry["low_row"]) * geometry["strides"][0]
    shared = len(values) > 1
    cells, data, weight = native.scatter_pairs(
        value=np.arange(rows, dtype=float) if shared else values[0],
        extra=np.ones(rows) if shared else extras[0],
        **geometry,
    )
    valid = np.isfinite(data) & np.isfinite(weight) & (weight != 0)
    cells, data, weight = cells[valid], data[valid], weight[valid]
    output = np.empty((len(values), size))
    for i, (field, factor) in enumerate(zip(values, extras, strict=True)):
        if shared:
            column = _Column([], field, factor, None, None)
            index, x, w, _ = column.gather(cells, data.astype(np.intp), weight, size)
        else:
            index, x, w = cells, data, weight
        output[i] = np.bincount(index, weights=x * w, minlength=size)
    return output


def _check(native, args):
    with np.errstate(over="ignore", invalid="ignore"):
        expected = _pairs_then_bincount(native, **args)
    for threads in (1, 4, 4):
        actual = native.scatter_sums(**args, threads=threads)
        assert actual.dtype == np.float64
        assert actual.flags.owndata and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    return expected


@pytest.mark.parametrize("high", [3, 11])
@pytest.mark.parametrize("fields", [1, 4])
def test_independent_masks_strided_views_and_nonzero_slab_origin(native, high, fields):
    rng = np.random.default_rng(127)
    n = 197
    xyz = rng.uniform(-1, 3, (n, 3))
    xyz[:, 0] *= 8
    smooth = rng.uniform(0.1, 1.5, n).astype(np.float32)
    x = np.ndarray(n, dtype=float, buffer=bytearray(n * 8 + 1), offset=1)
    x[:] = rng.normal(size=n)
    x[::7] = np.nan
    signed = rng.normal(size=n).astype(np.float32)
    signed[::5], signed[::11] = -np.inf, 0.0
    ones = np.broadcast_to(1.0, n)
    values = [x[::-1], xyz[:, 1], ones, np.full(n, np.nan)]
    extras = [signed[::-1], ones, ones, signed]
    for view in values + extras:
        view.setflags(write=False)
    args = _inputs(n)
    args.update(
        position=xyz[::-1, ::-2],
        smoothing=smooth[::-1],
        support=2 * smooth[::-1],
        values=values[:fields],
        extras=extras[:fields],
        table=np.linspace(0, 1, 129, dtype=np.float32)[::-1],
        measure=0.03125,
        origins=[-0.35, -0.65],
        widths=[0.25, 0.125],
        counts=[13, 163],
        strides=[163, 1],
        low_row=2,
        high_row=high,
    )
    result = _check(native, args)
    assert np.any(result[0])
    if fields > 1:
        assert not np.any(result[-1])


def test_tall_slab_samples_both_sides_of_table_and_support_edges(native):
    # Group centres sit next to row partition boundaries. At distance 1,
    # table index 0 changes to 1. At distance 2 the support ends.
    centre = np.array([17.5, 33.5, 49.5])
    x = np.stack([np.nextafter(centre, 0), centre, np.nextafter(centre, np.inf)]).ravel()
    args = _inputs(len(x))
    args.update(
        position=np.column_stack([x, np.full_like(x, 0.5)]),
        values=[np.repeat([2.0, 8.0, 32.0], 3).astype(np.dtype(float).newbyteorder())],
        table=np.array([5.0, 7.0, 11.0, 13.0]),
        counts=[68, 2],
        strides=[2, 1],
        low_row=1,
        high_row=65,
    )
    result = _check(native, args).reshape(64, 2)
    np.testing.assert_array_equal(result[[14, 30, 46], 0], 26.0)
    np.testing.assert_array_equal(result[[15, 31, 47], 0], 290.0)


def test_each_product_rounds_before_adding_in_particle_order(native):
    args = _inputs(5)
    # A fused multiply-add would leave -2**-54 instead of zero in the first field.
    args.update(
        values=[np.array([-1, 1 + 2.0**-27, 0, 0, 0]), np.array([1e16, 1, -1e16, 3, -1])],
        extras=[np.array([1, 1 - 2.0**-27, 1, 1, 1]), np.ones(5)],
    )
    result = _check(native, args)
    np.testing.assert_array_equal(result[:, 0], [0.0, 2.0])


def test_wide_support_extreme_normalization_and_overflowing_product(native):
    args = _inputs()
    h = np.array([2.0**65, 1e-155, 1e308, 1.0])
    args.update(
        smoothing=h,
        support=np.array([2.0**66, 2e-155, np.inf, 2.0]),
        values=[np.array([1.0, 3.0, 1.0, 1e308]), np.ones(4)],
        extras=[np.array([-1.0, 2.0, 4.0, 2.0]), np.ones(4)],
    )
    result = _check(native, args)
    assert np.isposinf(result[0, 0])
    assert result[0, -1] == -(2.0**-130)


@pytest.mark.parametrize("empty", ["particles", "slab", "support", "table"])
def test_empty_totals_are_positive_zero(native, empty):
    args = _inputs(0 if empty == "particles" else 4)
    if empty == "slab":
        args["low_row"] = args["high_row"]
    elif empty == "support":
        args["position"][:] = -100.0
    elif empty == "table":
        args["table"] = np.empty(0)
    assert not np.any(_check(native, args))


@pytest.mark.parametrize(
    "overrides",
    [
        {"position": np.ones((4, 3))},
        {"values": [], "extras": []},
        {"values": [np.ones(4), np.ones(4)]},
        {"extras": [np.ones((4, 1))]},
        {"smoothing": np.ones(3)},
        {"support": np.full(4, np.nan)},
        {"table": np.ones((2, 2))},
        {"origins": [1.0]},
        {"widths": [0.0, 1.0]},
        {"strides": [1, 1]},
        {"strides": [2**63 - 1, 1]},
        {"low_row": -1},
    ],
)
def test_malformed_inputs_raise_value_error(native, overrides):
    with pytest.raises(ValueError):
        native.scatter_sums(**(_inputs() | overrides))


def test_output_size_checked_with_all_fields_before_allocation(native):
    side = 2**30 - 1
    args = _inputs()
    args.update(
        counts=[side, side], strides=[side, 1], high_row=side, values=args["values"] * 2, extras=args["extras"] * 2
    )
    with pytest.raises(OverflowError):
        native.scatter_sums(**args)
