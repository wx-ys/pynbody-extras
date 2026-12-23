"""Compare ordered native positions with independent NumPy scans on each ray."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.volume import gradients, transfer


@pytest.mark.parametrize("directions", [True, False])
def test_independent_strided_rays(monkeypatch, directions):
    require_native()
    from pynbodyext import _native

    start = np.zeros((4, 6))[:, ::2]
    start[2] = [1.5, 2, 3]
    end = np.array([[1, 0, 0], [0, 0, 1], [1, 1, 1], [1e16, 0, 0]], float)[::-1]
    lengths = np.array([0.75, 0.25, 3, 1e16])[::-1]
    offsets = np.repeat(np.array([0, 1, 1, 2, 4], dtype=np.intp), 2)[::2]
    args = start, end, lengths, offsets
    for array in args:
        array.flags.writeable = False
    mid, unit = _native.volume_midpoints(*args, directions)
    monkeypatch.setattr(transfer, "_volume_kernel", lambda name: None)
    expected, direction = gradients._midpoints(*args)
    np.testing.assert_allclose(mid, expected, rtol=1e-15)
    np.testing.assert_allclose(unit, direction if directions else direction[:0], rtol=1e-15)
    np.testing.assert_array_equal(mid[-2:, 0], [0.125, 0.625])


def test_midpoint_validation_and_declined_buffers():
    require_native()
    from pynbodyext import _native

    kernel = _native.volume_midpoints
    start, end = np.zeros((2, 3)), np.ones((2, 3))
    lengths, offsets = np.ones(2), np.arange(3, dtype=np.intp)
    for bad in ([], [0], [1, 1, 2], [0, -1, 2], [0, 3, 2], [0, 1, 1]):
        with pytest.raises(ValueError):
            kernel(start, end, lengths, np.asarray(bad, dtype=np.intp))
    for bad in (end[:1], end[:, :2], start, end * np.inf):
        with pytest.raises(ValueError):
            kernel(start, bad, lengths, offsets)
    for bad in (lengths[:, None], -lengths, lengths * np.nan, lengths * np.inf):
        with pytest.raises(ValueError):
            kernel(start, end, bad, offsets)
    unaligned = np.ndarray((2, 3), float, buffer=bytearray(49), offset=1)
    assert kernel(unaligned, end, lengths, offsets) is None
    assert kernel(start.astype(int), end, lengths, offsets) is None
    assert kernel(start[:0], end[:0], lengths[:0], offsets[:1])[0].shape == (0, 3)
