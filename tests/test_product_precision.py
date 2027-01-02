"""Unit ownership, exact labels and stable HDF5 reductions."""

import math

import h5py
import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.properties import (
    iter_product_chunks,
    read_fields,
    read_product,
    reduce_product,
    write_fields,
    write_fits,
    write_product,
)


def plane(field):
    return {"axes": ("x", "y"), "edges": ([0, 1, 2], [0, 1, 2]), "values": field}


@pytest.mark.parametrize(
    "writer,extension", [(write_product, "h5"), (write_fields, "h5"), (write_fits, "fits"), (write_fields, "fits")]
)
@pytest.mark.parametrize(
    "rows",
    [
        [SimArray([1.0, 2.0], "kg"), SimArray([3.0, 4.0], "Msol")],
        [np.ma.array([1.0, 200.0], mask=[False, True]), [3.0, 4.0]],
    ],
)
def test_nested_metadata_fails_before_opening(tmp_path, writer, extension, rows):
    path = tmp_path / ("grid." + extension)
    with pytest.raises(ValueError, match="mask|units"):
        writer(plane(rows), path)
    assert not path.exists()


@pytest.mark.parametrize("row", [SimArray([3.0, 4.0], "Msol"), np.ma.array([3.0, 4.0], mask=[False, True])])
def test_streamed_metadata_leaves_incomplete_file(tmp_path, row):
    path = tmp_path / "partial.h5"

    def produce(region):
        return [row] if region[0].start else [[1.0, 2.0]]

    with pytest.raises(ValueError, match="mask|units"):
        write_product(plane(produce), path, chunks=(1, 2))
    with pytest.raises(ValueError, match="Incomplete"):
        read_product(path)
    with pytest.raises(ValueError, match="Incomplete"):
        reduce_product(path, 0)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("mode", ["plain", "valid", "masked", "implicit"])
def test_mask_never_merges_neighbouring_integers(tmp_path, dtype, mode):
    path = tmp_path / "labels.h5"
    n = 2**53
    data = SimArray(np.array([[n, n + 1], [0, 17]], dtype=dtype), "1")
    mask = np.array([[False, False], [False, mode in ("masked", "implicit")]])
    options = {} if mode in ("plain", "implicit") else {"masks": {"values": mask}}
    grid = plane(np.ma.array(data, mask=mask) if mode == "implicit" else data)
    write_fields(grid, path, **options)
    with h5py.File(path) as f:
        assert f["values"].dtype == dtype
    for out in (read_fields(path), read_product(path)):
        field = out["values"]
        assert field.dtype == dtype
        assert int(field[0, 0]) == n and int(field[0, 1]) == n + 1
        if mask.any():
            assert np.ma.is_masked(field[1, 1])
    if mode != "plain":
        np.testing.assert_array_equal(read_fields(path)["masks"]["values"], mask)
    assert int(read_fields(path, region=(slice(0, 1), slice(1, 2)))["values"][0, 0]) == n + 1
    if mask.any():
        assert np.isnan(reduce_product(path, "y")[1])
        assert np.ma.is_masked(list(iter_product_chunks(path, chunks=(1, 2)))[-1][1]["values"][0, 1])
    np.testing.assert_array_equal(data, np.array([[n, n + 1], [0, 17]], dtype=dtype))


@pytest.mark.parametrize("writer", [write_fields, write_fits])
@pytest.mark.parametrize("value", [2**53 + 1, -(2**53 + 1), 2**64 - 1])
def test_fits_rejects_integer_rounding_before_creation(tmp_path, writer, value):
    data = np.array([[value, 1], [2, 3]], dtype=np.uint64 if value > 2**63 else np.int64)
    path = tmp_path / "labels.fits"
    with pytest.raises(ValueError, match="integer|float64"):
        writer(plane(data), path)
    assert not path.exists()


def test_fits_accepts_exact_wide_values_and_ignores_hidden_label(tmp_path):
    n = 2**54
    data = SimArray(np.array([[n, n + 1], [0, 1]], dtype=np.int64), "1")
    mask = np.array([[False, True], [False, False]])
    path = tmp_path / "exact.fits"
    write_fields(plane(data), path, masks={"values": mask})
    loaded = read_fields(path)
    np.testing.assert_allclose(loaded["values"], [[n, np.nan], [0.0, 1.0]])
    np.testing.assert_array_equal(loaded["masks"]["values"], mask)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("reduction", ["sum", "mean", "integral"])
def test_cancellation_is_independent_of_tiles_and_crops(tmp_path, axis, reduction):
    path = tmp_path / "data.h5"
    coordinates = [np.arange(4.0), np.arange(5.0)]
    edges = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 17.0])
    coordinates.insert(axis, edges)
    terms = np.array([9.0, 1e16, 1.0, -1e16, 1.0, 13.0])
    sample = terms / np.diff(edges) if reduction == "integral" else terms
    data = np.broadcast_to(sample, (3, 4, 6)).copy()
    data[1, 2, 2] = np.nan
    data[2, 1, 2] = np.inf
    grid = {"axes": tuple("xyz"), "edges": tuple(coordinates), "values": SimArray(np.moveaxis(data, 2, axis), "K")}
    write_product(grid, path)
    region = [slice(1, 3), slice(1, 4)]
    region.insert(axis, slice(1, 5))
    expected = np.full((2, 3), math.fsum(terms[1:5]) / (4 if reduction == "mean" else 1))
    expected[0, 1], expected[1, 0] = np.nan, np.inf
    for size in range(1, 5):
        chunks = [2, 2]
        chunks.insert(axis, size)
        output = reduce_product(path, axis, reduction=reduction, chunks=tuple(chunks), region=tuple(region))
        np.testing.assert_array_equal(output.in_units("K kpc" if reduction == "integral" else "K"), expected)


def test_one_dimensional_reduction_and_opposite_infinities(tmp_path):
    for i, values in enumerate(([1e16, 1.0, -1e16, 1.0], [np.inf, 1.0, -np.inf, 1.0])):
        path = tmp_path / f"data{i}.h5"
        write_product({"axes": ("x",), "edges": (np.arange(5.0),), "values": values}, path)
        with np.errstate(invalid="ignore"):
            for length in (1, 2, 3, 4):
                total = reduce_product(path, "x", chunks=(length,))
                assert np.isnan(total) if i else total == 2.0


def test_secondary_vector_preserves_units_mask_and_wide_labels(tmp_path):
    mask = np.zeros((2, 2, 3), dtype=bool)
    mask[1, 0, 2] = True
    labels = np.full((2, 2, 3), 2**53 + 1, dtype=np.int64)
    grid = dict(plane(np.ones((2, 2))), flow=SimArray(labels, "km s^-1"))
    hdf, fits = tmp_path / "data.h5", tmp_path / "data.fits"
    kwargs = {"fields": ("values", "flow"), "masks": {"flow": mask}}
    write_fields(grid, hdf, **kwargs)
    for fields in (None, ("flow",)):
        out = read_fields(hdf, fields=fields)
        data = out["flow"]
        assert data.data.units == grid["flow"].units
        np.testing.assert_array_equal(data.mask, mask)
        np.testing.assert_array_equal(data.compressed(), labels[~mask])
    with pytest.raises(ValueError, match="integer"):
        write_fields(grid, fits, **kwargs)
    assert not fits.exists()
