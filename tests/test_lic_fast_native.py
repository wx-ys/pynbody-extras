"""Compare the compiled Fast LIC batch and its deterministic NumPy fallback."""

import numpy as np
import pytest
from native_helpers import native_module  # noqa: F401 - native module fixture

from pynbodyext.imaging.image import _lic_fast
from pynbodyext.util import deps


@pytest.mark.parametrize("kernel", ["hann", "box"])
def test_native_fast_paths_and_fallback_consume_the_same_streamlines(native, monkeypatch, kernel):
    # Exercise the compatibility branch for an older, batch-only extension.
    monkeypatch.delattr(native, "lic_fast", raising=False)
    batch = native.lic_fast_batch
    calls = []

    def record(*args):
        calls.append(args[2].copy())
        return batch(*args)

    y, x = np.mgrid[-69:70, -105:106]
    field = -y + 1j * x
    field[:, 105] = np.nan
    field[20:28, 9:16] = np.nan
    noise = np.random.default_rng(10).random(field.shape)
    field.flags.writeable = noise.flags.writeable = False
    monkeypatch.setattr(native, "lic_fast_batch", record)
    first = _lic_fast.fast_lic(field, noise, 13, 0.8, kernel)
    assert len(calls) > 1 and sum(map(len, calls)) < field.size // 4
    np.testing.assert_array_equal(first, _lic_fast.fast_lic(field, noise, 13, 0.8, kernel))
    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    expected = _lic_fast.fast_lic(field, noise, 13, 0.8, kernel)
    np.testing.assert_allclose(first, expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(np.isfinite(first), np.isfinite(field))


def _unaligned(values):
    target = np.ndarray(values.shape, dtype=values.dtype, buffer=bytearray(values.nbytes + 1), offset=1)
    target[...] = values
    target.flags.writeable = False
    return target


def test_native_fast_batch_owns_results_and_repairs_unaligned_inputs(native):
    field = np.ones((1, 6), dtype=complex)
    noise = np.arange(6, dtype=float)[None, :] / 6
    indices = np.array([0, 4], dtype=np.intp)
    inputs = list(map(_unaligned, (field, noise, indices)))
    ids, values, weights = native.lic_fast_batch(*inputs, 1, 2, 1.0, "box")
    for output in (ids, values, weights):
        assert output.shape == (3, 2)
        assert all(not np.shares_memory(output, array) for array in inputs)
    np.testing.assert_array_equal(ids[weights > 0], [3, 0, 4, 1, 5])
    np.testing.assert_array_equal(weights, [[0, 1], [1, 1], [1, 1]])
    np.testing.assert_allclose(values, np.array([[0, 3], [1, 3.5], [1.5, 4]]) / 6)
    for before, after in zip((field, noise, indices), inputs, strict=True):
        np.testing.assert_array_equal(before, after)


def test_native_fast_batch_rejects_invalid_indices_shapes_and_settings(native):
    field = np.ones((5, 7), dtype=complex)
    noise = np.ones(field.shape)
    args = [field, noise, np.array([1, 3], dtype=np.intp), 5, 3, 0.75, "hann"]
    for position, bad in [
        (0, field[0]),
        (0, field[:0]),
        (1, noise[0]),
        (1, noise.T),
        (2, [[0, 1]]),
        (2, [-1]),
        (2, [field.size]),
        (3, -1),
        (4, 0),
        (4, 2**30),
        (5, 0),
        (5, 1.1),
        (5, np.nan),
        (6, "other"),
    ]:
        invalid = args.copy()
        invalid[position] = bad
        with pytest.raises(ValueError):
            native.lic_fast_batch(*invalid)
