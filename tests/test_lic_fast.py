"""Streamline reuse should preserve aligned convolutions and stop at invalid pixels."""

import numpy as np
import pytest

from pynbodyext.imaging.image import _lic_fast


@pytest.mark.parametrize("kernel", ["box", "hann"])
@pytest.mark.parametrize("direction", [1, 1j])
def test_aligned_fast_windows_match_direct_convolution(kernel, direction):
    field = np.full((39, 91), direction, dtype=complex)
    noise = np.random.default_rng(98).random(field.shape)
    texture = _lic_fast.fast_lic(field, noise, 6, 1, kernel)
    weights = np.ones(13) if kernel == "box" else np.hanning(15)[1:-1]
    axis = 1 if direction == 1 else 0
    sums = np.apply_along_axis(np.convolve, axis, noise, weights, mode="same")
    count = np.apply_along_axis(np.convolve, axis, np.ones_like(noise), weights, mode="same")
    np.testing.assert_allclose(texture, sums / count, atol=1e-13, rtol=0)


@pytest.mark.parametrize("kernel", ["box", "hann"])
def test_curved_fast_paths_are_reversible_and_preserve_holes(kernel):
    y, x = np.mgrid[-40:41, -53:54]
    field = -y + 1j * x
    field[:, 53] = np.nan
    field[15:20, 11:17] = np.nan
    field[17, 13] = 1
    noise = np.random.default_rng(47).random(field.shape)
    actual = _lic_fast.fast_lic(field, noise, 12, 0.8, kernel)
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(field))
    np.testing.assert_allclose(actual, _lic_fast.fast_lic(-field, noise, 12, 0.8, kernel), rtol=0, atol=1e-13)
    assert actual[17, 13] == pytest.approx(noise[17, 13])
    assert 0 <= np.nanmin(actual) < np.nanmax(actual) <= 1
    noise[:, 53:] = 0
    changed = _lic_fast.fast_lic(field, noise, 12, 0.8, kernel)
    np.testing.assert_array_equal(actual[:, :53], changed[:, :53])


def test_shared_paths_use_fewer_seeds_than_output_pixels(monkeypatch):
    # Count batches on the independent reference path. The compiled plan
    # exposes its own seed count without entering the Python iterator.
    monkeypatch.setattr(_lic_fast.deps, "_native_symbol", lambda name: None)
    field = np.ones((96, 176), dtype=complex)
    noise = np.random.default_rng(1).random(field.shape)
    batches = _lic_fast._seed_batches
    seeds = []

    def count_seeds(*args):
        for indices, span in batches(*args):
            seeds.append(indices.size)
            yield indices, span

    monkeypatch.setattr(_lic_fast, "_seed_batches", count_seeds)
    actual = _lic_fast.fast_lic(field, noise, 18, 0.8, "box")
    assert np.isfinite(actual).all()
    assert 0 < sum(seeds) < field.size // 4


def test_empty_fast_field_and_stagnation():
    noise = np.array([[0.3, 0.8]])
    field = np.array([[1, -1]], complex)
    np.testing.assert_allclose(_lic_fast.fast_lic(field, noise, 2, 1, "box"), noise)
    field[:] = np.nan
    assert np.isnan(_lic_fast.fast_lic(field, noise, 2, 1, "box")).all()
