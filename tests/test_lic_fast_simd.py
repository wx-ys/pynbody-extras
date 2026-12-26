"""Check scalar and automatic Fast LIC replay against ordered native batches."""

import numpy as np
import pytest
from native_helpers import native_module  # noqa: F401 - native module fixture
from test_lic_fast_plan_native import _reference


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (6, 1), (1, 7)])
def test_fast_plan_counts_reachable_samples_without_padding(native, shape):
    # All seeds fit in one batch. Each path reaches both ends in half-pixel
    # steps, giving totals with remainders 1, 2 and 3 for four-wide replay.
    field = np.full(shape, 1 if shape[0] == 1 else 1j, dtype=complex)
    noise = np.random.default_rng(5).random(shape)
    ranks = np.random.default_rng(0).permutation(field.size)
    args = (field, noise, 5, 0.5, "hann")
    expected, seeds = _reference(native.lic_fast_batch, *args)
    first, plan = native.lic_fast(*args, ranks, 1 << 20)
    assert plan.simd_width in (1, 2, 4)
    assert plan.sample_count == seeds * (2 * field.size - 1)
    with pytest.raises(AttributeError):
        plan.simd_width = 1
    with pytest.raises(AttributeError):
        plan.sample_count = 0
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(plan.render(noise, "hann"), expected)
    np.testing.assert_array_equal(plan.render(noise, "hann", simd=False), expected)


def test_fast_replay_strided_noise_masked_curves_and_exact_budget(native):
    y, x = np.indices((41, 67))
    field = (20.3 - y + 1j * (x - 33.2))[:, ::-1]
    field[:, 17] = np.nan
    field[5:9, 8:14] = np.nan
    ranks = np.random.default_rng(0).permutation(np.isfinite(field).sum())
    noise = np.random.default_rng(1).random(field.shape)
    args = (field, noise, 9, 0.8, "box", ranks)
    first, plan = native.lic_fast(*args, 8 << 20)
    exact, retained = native.lic_fast(*args, plan.nbytes)
    uncached, rejected = native.lic_fast(*args, plan.nbytes - 1)
    assert rejected is None and retained.nbytes == plan.nbytes
    assert retained.sample_count == plan.sample_count > plan.seed_count
    np.testing.assert_array_equal(exact, first)
    np.testing.assert_array_equal(uncached, first)

    for seed, kernel in ((13, "hann"), (27, "box")):
        texture = np.random.default_rng(seed).random((41, 134))[::-1, ::2]
        texture[0, 1], texture[-1, -2], texture[20, 31] = np.nan, np.inf, -np.inf
        texture.flags.writeable = False
        expected, _ = _reference(native.lic_fast_batch, field, texture, 9, 0.8, kernel)
        np.testing.assert_array_equal(np.isfinite(expected), np.isfinite(field))
        np.testing.assert_array_equal(retained.render(texture, kernel, simd=False), expected)
        np.testing.assert_array_equal(retained.render(texture, kernel), expected)


def test_fast_plan_retained_storage_on_regular_detector(native):
    y, x = np.indices((128, 192))
    field = 63.8 - y + 1j * (x - 95.3)
    noise = np.random.default_rng(8).random(field.shape)
    ranks = np.random.default_rng(0).permutation(field.size)
    args = (field, noise, 22, 0.8, "hann", ranks)
    _, plan = native.lic_fast(*args, 32 << 20)
    limit = 8 * field.size + 17 * plan.sample_count + 48 * plan.seed_count + 8192
    assert plan.nbytes <= limit
    _, exact = native.lic_fast(*args, plan.nbytes)
    _, short = native.lic_fast(*args, plan.nbytes - 1)
    assert exact.nbytes == plan.nbytes and short is None


def test_fast_partitioned_replay_preserves_order_and_subpixel_precision(native):
    y, x = np.indices((193, 353))
    field = 96.3 - y + 1j * (x - 176.6)
    field[::17, 45:311] = np.nan
    field[45:65] = 1  # Half-pixel ties and repeated hits in the same row.
    field[96:99] = np.where(x[96:99] % 2, -2e-100, 1e-100)
    # Samples next to zero can need all the fraction bits of a double.
    field[:3] = 1 + 0.12345678901234567j
    field[:, :3] = 0.23456789012345678 + 1j
    ranks = np.random.default_rng(0).permutation(np.isfinite(field).sum())
    noise = np.random.default_rng(4).random(field.shape)
    first, plan = native.lic_fast(field, noise, 13, 0.5, "hann", ranks, 64 << 20)
    assert plan.seed_count > ranks.size // 26  # More than the initial batch.
    fresh = np.random.default_rng(9).random(field.shape)
    for texture, kernel in ((noise, "hann"), (fresh, "box")):
        expected, _ = _reference(native.lic_fast_batch, field, texture, 13, 0.5, kernel)
        if texture is noise:
            np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(plan.render(texture, kernel), expected)
        np.testing.assert_array_equal(plan.render(texture, kernel, simd=False), expected)
