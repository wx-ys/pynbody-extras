"""The fast cubic harmonics use the same coefficients as a direct trigonometric sum."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native


@pytest.mark.parametrize("radius", [1, 9, 80])
def test_native_harmonics_follow_direct_phases_and_thread_invariant_reductions(radius):
    rng = np.random.default_rng(3812)
    box = 1.63
    indices = rng.integers(-radius, radius + 1, (198, 3), dtype=np.int32)
    axis = np.arange(-radius, radius + 1, dtype=np.int32)
    # Contiguous z runs, duplicates and a tile with a fractional last block.
    indices = np.vstack((indices, np.column_stack((axis * 0 + 1, axis * 0, axis))))
    modes = _native.GravityModes(indices, box)
    wave = indices * (2 * np.pi / box)
    pos = (rng.uniform(0, box, (1032, 3)).astype(np.float32))[::-1]
    mass = rng.random(1032)[::-1]
    mass /= mass.sum()
    ref = (mass[:, None] * np.exp(-1j * np.einsum("ia,ka->ik", pos, wave))).sum(axis=0)
    coeff = modes.project(pos, mass, 1)
    np.testing.assert_allclose(coeff, ref, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(coeff, modes.project(pos, mass, 4))
    q = rng.random((137, 3)) * box
    phi, acc, tidal = modes.evaluate(q, coeff, 3, True)
    values = np.exp(1j * (q @ wave.T)) * coeff
    expected = (-values.real.sum(axis=1), -values.imag @ wave, -np.einsum("ia,aj,ak->ijk", values.real, wave, wave))
    for actual, target in zip((phi, acc, tidal), expected, strict=True):
        assert np.linalg.norm(actual - target) < 1e-13 * np.linalg.norm(target)
    serial = modes.evaluate(q, coeff, 1, False)
    np.testing.assert_array_equal(serial[0], phi)
    np.testing.assert_array_equal(serial[1], acc)
    assert serial[2].shape == (0, 3, 3)


def test_native_mode_shape_range_and_type_guards():
    for bad in [np.ones((3, 2), np.int32), np.empty((0, 3), np.int32), np.full((1, 3), -81, dtype=np.int32)]:
        with pytest.raises(ValueError):
            _native.GravityModes(bad, 1.0)
    good = np.ones((10, 3), dtype=np.int32)
    with pytest.raises(ValueError):
        _native.GravityModes(good, np.nan)
    with pytest.raises(TypeError):
        _native.GravityModes(good.astype(float), 1.0)
    modes = _native.GravityModes(good, 1.0)
    with pytest.raises(ValueError):
        modes.evaluate(np.zeros((2, 3)), np.zeros(9, dtype=complex), 1, False)
    with pytest.raises(ValueError):
        modes.project(np.zeros((2, 3)), np.zeros(3), 1)
