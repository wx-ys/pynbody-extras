"""Keep whole-detector Fast LIC and cached geometry equivalent to ordered seed batches."""

import weakref

import numpy as np
import pytest
from native_helpers import native_module  # noqa: F401 - native module fixture

from pynbodyext.imaging.image import _lic_fast


def _reference(batch, field, noise, steps, step, kernel):
    total, weights = np.zeros(field.size), np.zeros(field.size)
    count = 0
    for indices, span in _lic_fast._seed_batches(field, weights, steps):
        count += len(indices)
        ids, values, support = batch(field, noise, indices, span, steps, step, kernel)
        np.add.at(total, ids, values)
        np.add.at(weights, ids, support)
    image = np.divide(total, weights, out=np.full_like(total, np.nan), where=weights > 0)
    return image.reshape(field.shape), count


def _inputs():
    y, x = np.mgrid[-53:54, -80:81]
    field = -y + 1j * x
    field[:, 80] = np.nan
    field[20:26, 30:38] = np.nan
    field[22, 34] = 1
    noise = np.random.default_rng(27).random(field.shape)
    ranks = np.random.default_rng(0).permutation(np.isfinite(field).sum())
    return field, noise, ranks


@pytest.mark.parametrize("kernel", ["box", "hann"])
def test_fast_plan_replays_original_batches_and_owns_no_inputs(native, kernel):
    field, noise, ranks = _inputs()
    args = (field, noise, 13, 0.8, kernel)
    reference, seeds = _reference(native.lic_fast_batch, *args)
    numpy_reference, _ = _reference(_lic_fast._numpy_batch, *args)
    np.testing.assert_allclose(reference, numpy_reference, rtol=0, atol=1e-12)
    streaming, none = native.lic_fast(*args, ranks, 0)
    assert none is None
    np.testing.assert_array_equal(streaming, reference)
    budget = 32 * 1024**2
    first, plan = native.lic_fast(*args, ranks, budget)
    np.testing.assert_array_equal(first, reference)
    assert 0 < plan.nbytes <= budget and plan.seed_count == seeds
    np.testing.assert_array_equal(plan.render(noise, kernel), reference)
    for limit in (1, plan.nbytes - 1, plan.nbytes):
        result, cached = native.lic_fast(*args, ranks, limit)
        np.testing.assert_array_equal(result, reference)
        assert (cached is None) == (limit < plan.nbytes)

    other = "hann" if kernel == "box" else "box"
    fresh = np.random.default_rng(92).random(field.shape)[:, ::-1]
    expected, _ = _reference(native.lic_fast_batch, field, fresh, 13, 0.8, other)
    refs = [weakref.ref(a) for a in (field, noise, ranks)]
    field[:] = np.nan
    noise[:] = first[:] = 0.0
    del args, field, noise, ranks
    assert all(ref() is None for ref in refs)
    replay = plan.render(fresh, other)
    np.testing.assert_array_equal(replay, expected)
    assert not np.shares_memory(replay, fresh)
    replay.fill(0.0)
    np.testing.assert_array_equal(plan.render(fresh, other), expected)


def _unaligned(values):
    result = np.ndarray(values.shape, values.dtype, buffer=bytearray(1 + values.nbytes), offset=1)
    result[...] = values
    result.flags.writeable = False
    return result


def test_fast_plan_repaired_inputs_and_empty_support(native):
    noise = np.arange(12.0).reshape(3, 4)
    for field in (np.full_like(noise, np.nan, dtype=complex), np.ones_like(noise, dtype=complex)):
        ranks = np.random.default_rng(0).permutation(np.isfinite(field).sum())
        expected, count = _reference(native.lic_fast_batch, field, noise, 4, 1, "box")
        first, plan = native.lic_fast(_unaligned(field), _unaligned(noise), 4, 1, "box", _unaligned(ranks), 65536)
        assert plan.seed_count == count
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(plan.render(_unaligned(noise), "box"), expected)


def test_invalid_fast_requests_and_plan_replay(native):
    field = np.ones((2, 3), complex)
    noise = np.ones(field.shape)
    ranks = np.arange(field.size)
    args = [field, noise, 3, 1, "box", ranks, 4096]
    _, plan = native.lic_fast(*args)
    for key, bad in [
        (0, field[:0]),
        (1, noise.T),
        (2, 0),
        (2, 262081),
        (3, np.nan),
        (3, 1.25),
        (4, "wrong"),
        (5, ranks[:-1]),
        (5, ranks + 1),
        (5, ranks - 1),
        (5, np.zeros_like(ranks)),
        (5, ranks.reshape(field.shape)),
        (5, ranks.astype(float)),
        (6, -1),
    ]:
        invalid = args.copy()
        invalid[key] = bad
        with pytest.raises(ValueError):
            native.lic_fast(*invalid)
    with pytest.raises(ValueError):
        plan.render(noise.T, "box")
    with pytest.raises(ValueError):
        plan.render(noise, "other")
