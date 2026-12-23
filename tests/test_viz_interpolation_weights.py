"""Sparse site interpolation and its volume-weighted transpose share the same coefficients."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.volume import transfer


@pytest.fixture(params=["numpy", "native"])
def weights(request, monkeypatch):
    if request.param == "numpy":
        monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    else:
        require_native()
        from pynbodyext import _native

        assert callable(_native.viz_sample_weights)
        assert callable(_native.viz_weight_support)
    from pynbodyext.imaging.volume import _interpolation_weights

    return _interpolation_weights


def csr(offsets, indices, values):
    return np.array(offsets, dtype=np.intp), np.array(indices, dtype=np.intp), np.array(values, dtype=float)


def test_repeated_site_images_and_conservation(weights):
    # The same site can contribute through multiple images of a periodic box.
    matrix = csr([0, 3, 5, 7], [0, 1, 0, 0, 2, 2, 0], [0.2, 0.5, 0.3, 0.1, 0.9, 0.75, 0.25])
    dv = np.array([1.0, 0.25, 4.0])
    field = np.array([-2.0, 3.0, 4.0, 19.0])
    for array in (*matrix, dv, field):
        array.flags.writeable = False
    sites = weights.support(matrix, dv, len(field))
    np.testing.assert_allclose(sites, [1.525, 0.5, 3.225, 0])
    value = weights.sample(matrix, field)
    np.testing.assert_allclose(value, [0.5, 3.4, 2.5])
    np.testing.assert_allclose(value @ dv, sites @ field)
    np.testing.assert_allclose(sites.sum(), dv.sum())
    masses = np.array([3.25, 0.1, 17.1, 0.0])
    densities = np.divide(masses, sites, out=np.zeros_like(sites), where=sites > 0)
    np.testing.assert_allclose(weights.sample(matrix, densities) @ dv, masses.sum())


def test_empty_rows_missing_values_and_extreme_constants(weights):
    matrix = csr(
        [0, 0, 2, 3, 5, 6, 8, 10],
        [1, 2, 1, 0, 1, 3, 0, 0, 2, 2],
        [0, 1, 0, 0.99, 0.01, 1, 0.5, np.nextafter(0.5, 1), 1, 2],
    )
    peak = np.finfo(float).max
    for x in (peak, -peak):
        with np.errstate(over="raise", invalid="raise"):
            result = weights.sample(matrix, np.array([x, np.nan, 2, -np.inf]))
        np.testing.assert_array_equal(result, [np.nan, 2, np.nan, np.nan, np.nan, x, 6])
    for rows in (0, 3):
        empty = csr([0] * (rows + 1), [], [])
        np.testing.assert_array_equal(weights.sample(empty, np.zeros(0)), np.full(rows, np.nan))
        np.testing.assert_array_equal(weights.support(empty, np.ones(rows), 2), [0, 0])


def test_many_rows_match_explicit_reductions(weights):
    rng = np.random.default_rng(327)
    ids = rng.integers(0, 97, (10000, 9), dtype=np.intp)
    coeff = rng.random(ids.shape)
    coeff /= coeff.sum(axis=1, keepdims=True)
    dv = rng.uniform(0.1, 2, len(ids))
    field = rng.normal(size=97)
    matrix = np.arange(0, ids.size + 1, 9, dtype=np.intp), ids.ravel(), coeff.ravel()
    expected = np.sum(coeff * field[ids], axis=1)
    np.testing.assert_allclose(weights.sample(matrix, field), expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(weights.support(matrix, dv, len(field)) @ field, expected @ dv, rtol=1e-13)


def test_compensated_cancellation_and_small_coverage(weights):
    matrix = csr([0, 3], [0, 1, 2], [0.25, 0.5, 0.25])
    result = weights.sample(matrix, np.array([1e20, 2.0, -1e20]))
    assert result.item() == 1
    matrix = csr(np.arange(50001), np.zeros(50000), np.ones(50000))
    dv = np.full(50000, 1e-16)
    dv[0] = 1
    assert weights.support(matrix, dv, 1).item() == pytest.approx(1.0 + 49999e-16, rel=1e-15)


@pytest.mark.parametrize(
    "matrix",
    [
        csr([], [], []),
        csr([1, 1], [0], [1]),
        csr([0, 2], [0], [1]),
        csr([0, 1], [0], []),
        csr([0, 2, 1], [0], [1]),
        csr([0, -1, 1], [0], [1]),
        csr([0, 1], [-1], [0]),
        csr([0, 1], [1], [0]),
        csr([0, 1], [0], [-1]),
        csr([0, 1], [0], [np.nan]),
        csr([0, 1], [0], [np.inf]),
    ],
)
def test_reject_invalid_sparse_buffers(weights, matrix):
    with pytest.raises(ValueError):
        weights.sample(matrix, np.ones(1))
    with pytest.raises(ValueError):
        weights.support(matrix, np.ones(max(0, len(matrix[0]) - 1)), 1)


def test_reject_invalid_layout_and_volumes(weights):
    matrix = csr([0, 2, 3], [0, 0, 1], [0.2, 0.8, 1.0])
    a, b, w = matrix
    unaligned = np.ndarray(3, dtype=float, buffer=bytearray(25), offset=1)
    for bad in (w[:, None], w.astype("f4"), w.byteswap().view(w.dtype.newbyteorder()), unaligned, w[::-1]):
        with pytest.raises((ValueError, TypeError)):
            weights.sample((a, b, bad), np.ones(2))
        with pytest.raises((ValueError, TypeError)):
            weights.support((a, b, bad), np.ones(2), 2)
    for dv in (np.ones(1), np.array([0.0, 1]), np.array([-1.0, 1]), np.array([np.nan, 1]), np.array([1, np.inf])):
        with pytest.raises(ValueError):
            weights.support(matrix, dv, 2)
    for n in (True, np.timedelta64(2, "s"), 1.5, -1, 2**64):
        with pytest.raises((ValueError, TypeError)):
            weights.support(matrix, np.ones(2), n)
    for values in ([1.0, 2.0], np.ones((2, 1)), np.ones(2, dtype=np.float32)):
        with pytest.raises((ValueError, TypeError)):
            weights.sample(matrix, values)
    with pytest.raises(ValueError):
        weights.support(csr([0, 1, 2], [0, 0], [1, 1]), np.full(2, np.finfo(float).max), 1)
