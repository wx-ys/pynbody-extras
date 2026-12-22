"""Validate the borrowed Cartesian buffers and parallel line processing."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.calculate.bins import _volume_ops as ops


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("periodic", [False, True])
def test_strided_parallel_grid(dtype, periodic):
    require_native()
    from pynbodyext import _native

    rng = np.random.default_rng(337)
    data = rng.normal(size=(31, 43, 60)).astype(dtype)[::-1, :, ::-2]
    data[::3, ::7, ::4] = np.nan
    saved = data.copy()
    data.flags.writeable = False
    kernels = tuple(ops._gaussian(np.arange(n + 1), 1.5, periodic) for n in data.shape)
    actual = _native.volume_smooth(data, kernels, periodic)
    assert actual is not None
    np.testing.assert_allclose(actual, ops._smooth_reference(data, kernels, periodic), atol=1e-14)
    for axis, n in enumerate(data.shape):
        widths = rng.uniform(0.25, 1.25, n)[::-1]
        actual = _native.volume_gradient(data, axis, widths, periodic)
        assert actual is not None
        np.testing.assert_allclose(actual, ops._gradient_reference(data, axis, widths, periodic), atol=1e-14)
    np.testing.assert_array_equal(data, saved)


def test_grid_buffer_contract():
    require_native()
    from pynbodyext import _native

    smooth, gradient = _native.volume_smooth, _native.volume_gradient
    data = np.ones((2, 3, 4))
    kernels = (np.ones(1),) * 3
    widths = np.ones(3)
    for malformed in (data[:0], data[0]):
        with pytest.raises(ValueError):
            smooth(malformed, kernels, False)
        with pytest.raises(ValueError):
            gradient(malformed, 1, widths, False)
    for invalid in (np.ones(2), np.ones(5), np.array([np.nan]), np.zeros(1), np.ones((1, 1))):
        with pytest.raises(ValueError):
            smooth(data, (invalid, *kernels[1:]), True)
    for axis, invalid in ((-1, widths), (3, widths), (1, widths[:2]), (1, widths * np.inf), (1, -widths)):
        with pytest.raises(ValueError):
            gradient(data, axis, invalid, True)
    unaligned = np.ndarray(data.shape, float, buffer=bytearray(data.nbytes + 1), offset=1)
    for unsupported in (unaligned, data.astype(">f8"), data.astype(np.int64)):
        assert smooth(unsupported, kernels, False) is None
        assert gradient(unsupported, 1, widths, False) is None
    broadcast = np.broadcast_to(data[:1, :, :1], data.shape)
    np.testing.assert_array_equal(gradient(broadcast, 0, np.ones(2), True), 0)
    np.testing.assert_array_equal(smooth(broadcast, kernels, True), 1)


def test_integer_counts_reach_the_native_filters(monkeypatch):
    require_native()
    data = np.arange(24, dtype=np.int64).reshape((2, 3, 4))
    grid = VolumeData(axes=tuple("xyz"), edges=tuple(np.arange(n + 1) for n in data.shape), count=SimArray(data, "1"))

    def unexpected(*args):
        pytest.fail("Integer counts should be promoted before entering the native kernels.")

    monkeypatch.setattr(ops, "_smooth_reference", unexpected)
    monkeypatch.setattr(ops, "_gradient_reference", unexpected)
    np.testing.assert_allclose(ops.gradient_volume(grid, "z", "count")["count"], 1)
    np.testing.assert_allclose(ops.smooth_volume(grid, 0.5, "count")["count"].mean(), data.mean())
