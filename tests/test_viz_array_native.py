"""Precision, ownership and validation at the visualization array adapter."""

import numpy as np
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ndim", [2, 3])
def test_strided_masked_scale_and_copy(dtype, ndim):
    require_native()
    from pynbodyext import _native

    shape = (384, 512) if ndim == 2 else (32, 48, 112)
    rng = np.random.default_rng(926)
    data = rng.normal(size=shape).astype(dtype)[::-1, ..., ::2]
    data.flags.writeable = False
    mask = np.broadcast_to((np.arange(data.shape[-1]) % 5 == 0)[::-1], data.shape)
    for missing in (mask, None):
        out = _native.viz_array(data, missing, 4.125)
        assert out is not None and out.flags.c_contiguous and not np.shares_memory(out, data)
        expect = np.multiply(data, 4.125, dtype=float)
        if missing is not None:
            expect[missing] = np.nan
        np.testing.assert_array_equal(out, expect)
    repeat = np.broadcast_to(data[:1], data.shape)
    np.testing.assert_array_equal(_native.viz_array(repeat, None, 1), repeat)


def test_bad_native_inputs():
    require_native()
    from pynbodyext import _native

    fn = _native.viz_array
    field = np.ones((2, 3, 4))
    for bad in (field[0, 0], field[None], field[:0]):
        with pytest.raises(ValueError):
            fn(bad, None, 1)
    for mask in (np.ones(field.shape), np.ones((2, 3), bool), np.ones((2, 3, 5), bool)):
        with pytest.raises(ValueError):
            fn(field, mask, 1)
    for scale in (np.nan, np.inf, 0, -1):
        with pytest.raises(ValueError):
            fn(field, None, scale)
    unaligned = np.ndarray(field.shape, float, buffer=bytearray(field.nbytes + 1), offset=1)
    for bad in (unaligned, field.astype(">f8"), field.astype("i8")):
        assert fn(bad, None, 1) is None


def test_public_path_uses_fused_native_and_reference(monkeypatch):
    require_native()
    from pynbodyext import _native

    data = SimArray(np.arange(72.0, dtype=np.float32).reshape(3, 4, 6)[::-1], "pc")
    edges = tuple(np.arange(n + 1) for n in data.shape)
    mask = np.asarray(data) % 7 == 4
    calls = []
    original = _native.viz_array

    def probe(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(_native, "viz_array", probe)
    result = VolumeData.from_arrays(data, edges=edges, units="kpc", mask=mask)
    assert calls
    monkeypatch.delattr(_native, "viz_array")
    reference = VolumeData.from_arrays(data, edges=edges, units="kpc", mask=mask)
    np.testing.assert_array_equal(result["values"], reference["values"])
    assert np.isnan(result["values"][mask]).all()
