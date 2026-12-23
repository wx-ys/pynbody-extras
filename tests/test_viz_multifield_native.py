"""Shared sparse rows apply to independent fields and streamed source normalizations."""

from math import fsum

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.volume import _interpolation_weights as weights, transfer


@pytest.fixture(params=["numpy", "native"])
def kernels(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    else:
        require_native()
        from pynbodyext import _native

        assert callable(_native.viz_sample_weights_many)
        assert callable(_native.viz_accumulate_support)
    return weights


def csr(offsets, ids, coeff):
    return np.array(offsets, dtype=np.intp), np.array(ids, dtype=np.intp), np.array(coeff, dtype=float)


def test_independent_fields_invalid_samples_and_rounded_unity(kernels):
    matrix = csr([0, 0, 2, 4, 7, 8], [0, 1, 1, 2, 0, 1, 2, 2], [0, 1, 0.5, np.nextafter(0.5, 1), 0.25, 0.5, 0.25, 0])
    peak = np.finfo(float).max
    signed = np.array([1e20, 2, -1e20])
    fields = (np.array([np.nan, 2, np.inf]), np.full(3, peak), signed, np.full(3, -peak), signed)
    for a in (*matrix, *fields):
        a.flags.writeable = False
    with np.errstate(over="raise", invalid="raise"):
        out = kernels.sample_many(matrix, fields)
    assert out.shape == (5, 5) and out.flags.c_contiguous and out.dtype == np.float64
    assert not any(np.shares_memory(out, a) for a in fields)
    assert np.isnan(out[:, [0, 4]]).all()
    np.testing.assert_array_equal(out[0], [np.nan, 2, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(out[1, 1:4], peak)
    np.testing.assert_array_equal(out[3, 1:4], -peak)
    assert out[2, 3] == out[4, 3] == 1
    for row, values in zip(out, fields, strict=True):
        np.testing.assert_array_equal(row, kernels.sample(matrix, values))


def test_parallel_rows_and_transpose(kernels):
    rng = np.random.default_rng(325)
    n, rows, width = 73, 9000, 5
    ids = rng.integers(0, n, (rows, width), dtype=np.intp)
    coeff = rng.random(ids.shape)
    coeff /= coeff.sum(axis=1, keepdims=True)
    matrix = np.arange(0, ids.size + 1, width, dtype=np.intp), ids.ravel(), coeff.ravel()
    fields = tuple(rng.uniform(0.1, 2, n) for _ in range(9))
    dv = rng.uniform(0.25, 1, rows)
    out = kernels.sample_many(matrix, fields)
    assert out.shape == (len(fields), rows) and out.flags.c_contiguous
    norm = np.zeros(n)
    assert kernels.accumulate(matrix, dv, norm, np.zeros(n)) is None
    for row, field in zip(out, fields, strict=True):
        np.testing.assert_allclose(row, np.sum(coeff * field[ids], axis=1), rtol=2e-15)
        np.testing.assert_allclose(row @ dv, norm @ field, rtol=2e-14)


def test_source_compensation_survives_batch_boundaries(kernels):
    dv = np.r_[1.0, np.full(1023, 1e-16)]
    dv.flags.writeable = False
    expected = fsum(dv)
    states = []
    for batch in (len(dv), 31, 1):
        state = np.zeros(6)
        norm, error = state[:3], state[3:]
        for start in range(0, len(dv), batch):
            volume = dv[start : start + batch]
            # Two periodic images of site 2 contribute to every voxel.
            n = len(volume)
            matrix = csr(np.arange(0, 3 * n + 1, 3), np.tile([2, 0, 2], n), np.tile([0.25, 0.5, 0.25], n))
            for a in matrix:
                a.flags.writeable = False
            kernels.accumulate(matrix, volume, norm, error)
        np.testing.assert_array_equal(norm, [expected / 2, 0, expected / 2])
        states.append(state)
    for state in states[1:]:
        np.testing.assert_array_equal(state, states[0])


@pytest.mark.parametrize("rows", [0, 3])
def test_empty_rows_and_no_sites(kernels, rows):
    matrix = csr([0] * (rows + 1), [], [])
    out = kernels.sample_many(matrix, (np.zeros(0),))
    np.testing.assert_array_equal(out, np.full((1, rows), np.nan))
    kernels.accumulate(matrix, np.ones(rows), np.zeros(0), np.zeros(0))


def test_invalid_columns_and_state_buffers(kernels):
    matrix = csr([0, 1, 2], [0, 1], [1, 1])
    good = np.ones(2)
    for bad in (
        [1.0, 2.0],
        good[:, None],
        np.ones(3),
        good.astype("f4"),
        good.byteswap().view(good.dtype.newbyteorder()),
        np.ndarray(2, dtype=float, buffer=bytearray(17), offset=1),
        good[::-1],
    ):
        with pytest.raises((ValueError, TypeError)):
            kernels.sample_many(matrix, (good, bad))
        for buffers in ((bad, np.zeros(2)), (np.zeros(2), bad)):
            with pytest.raises((ValueError, TypeError)):
                kernels.accumulate(matrix, good, *buffers)
    for fields in ((), [good], good):
        with pytest.raises((ValueError, TypeError)):
            kernels.sample_many(matrix, fields)
    good.flags.writeable = False
    for buffers in ((good, np.zeros(2)), (np.zeros(2), good)):
        with pytest.raises(ValueError):
            kernels.accumulate(matrix, np.ones(2), *buffers)


def test_overlap_with_inputs_or_other_destination(kernels):
    matrix = csr([0, 1, 2], [0, 1], [1, 1])
    dv = np.ones(2)
    overlap = np.zeros(3)
    with pytest.raises(ValueError):
        kernels.accumulate(matrix, dv, overlap[:2], overlap[1:])
    for a in (*matrix, dv):
        view = a.view(np.float64)
        for pair in ((view, np.zeros(len(view))), (np.zeros(len(view)), view)):
            with pytest.raises(ValueError):
                kernels.accumulate(matrix, dv, *pair)


def test_reject_invalid_inputs_before_scatter(kernels):
    norm = np.zeros(2)
    error = np.zeros_like(norm)
    for matrix in (
        csr([0, 1, 2], [0, 2], [1, 0]),
        csr([0, 1, 2], [0, 1], [1, -1]),
        csr([0, 1, 2], [0, 1], [1, np.nan]),
        csr([0, 3, 2], [0, 1], [1, 1]),
    ):
        with pytest.raises(ValueError):
            kernels.sample_many(matrix, (np.ones(2),))
        with pytest.raises(ValueError):
            kernels.accumulate(matrix, np.ones(2), norm, error)
    matrix = csr([0, 1, 2], [0, 0], [1, 1])
    for dv in (np.ones(1), np.array([1.0, 0]), np.array([1.0, np.inf])):
        with pytest.raises(ValueError):
            kernels.accumulate(matrix, dv, norm, error)
    np.testing.assert_array_equal(norm, 0)
    np.testing.assert_array_equal(error, 0)
    with pytest.raises(ValueError):
        kernels.accumulate(matrix, np.full(2, np.finfo(float).max), norm, error)
