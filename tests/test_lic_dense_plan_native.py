"""Owned, byte-limited LIC paths must reproduce the one-shot native calls."""

import gc
import weakref

import numpy as np
import pytest
from native_helpers import native_module  # noqa: F401 - native module fixture


def _field():
    y, x = np.mgrid[-32:33, -48:49]
    field = -y + 1j * x
    field[:, 11] = np.nan
    field[7:15, 60:66] = np.nan
    field[32, 48] = np.nan
    return field


def _unaligned(a):
    arr = np.ndarray(a.shape, dtype=a.dtype, buffer=bytearray(a.nbytes + 1), offset=1)
    arr[...] = a
    arr.flags.writeable = False
    return arr


def test_dense_paths_own_geometry_and_reuse_it_for_different_textures_and_windows(native):
    field = _field()
    original = field.copy()
    ref = weakref.ref(field)
    plan = native.lic_paths(field, steps=9, step=0.8, sites=None, max_bytes=10**7)
    field[:] = 1
    del field
    gc.collect()
    assert ref() is None
    assert plan.nbytes == original.size * (1 + 18 * np.dtype("complex128").itemsize)
    with pytest.raises(AttributeError):
        plan.nbytes = 1

    rng = np.random.default_rng(47)
    noise = rng.random(original.shape)[:, ::-1]
    hann = np.hanning(21)[11:-1]
    for weights, ramp in [(hann, False), (np.ones(9), False), (np.arange(1, 10), True)]:
        texture = (noise < 0.2) if ramp else noise
        expected = native.lic_trace(original, texture, weights, 0.8, ramp)
        first = plan.trace(texture, weights, ramp)
        np.testing.assert_array_equal(first, expected)
        first[:] = -2
        np.testing.assert_array_equal(plan.trace(texture, weights, ramp), expected)
        noise = rng.random(original.shape)
    # A new texture can also be the result of an earlier pass.
    previous = plan.trace(noise, hann, False)
    np.testing.assert_array_equal(
        plan.trace(previous, hann, False), native.lic_trace(original, previous, hann, 0.8, False)
    )


def test_sparse_paths_own_seeds_and_field_and_exclude_invalid_sites(native):
    field = _field()
    sites = np.random.default_rng(129).random(field.shape) < 0.04
    sites[:, 11] = True
    expected = native.lic_disks(field, sites, 12, 0.75)
    plan = native.lic_paths(field, 12, 0.75, sites, 10**6)
    count = np.count_nonzero(sites & np.isfinite(field))
    assert plan.nbytes == field.size + count * (24 * np.dtype("complex128").itemsize + np.dtype(np.intp).itemsize)
    refs = weakref.ref(field), weakref.ref(sites)
    field[:] = np.nan
    sites[:] = False
    del field, sites
    gc.collect()
    assert all(ref() is None for ref in refs)
    output = plan.disks()
    np.testing.assert_array_equal(output, expected)
    output[:] = -2
    np.testing.assert_array_equal(plan.disks(), expected)


@pytest.mark.parametrize("sparse", [False, True])
def test_exact_budget_checked_before_allocating_paths(native, sparse):
    field = _field()
    sites = (field.real > 0) if sparse else None
    plan = native.lic_paths(field, 5, 1.0, sites, 10**7)
    assert native.lic_paths(field, 5, 1.0, sites, plan.nbytes - 1) is None
    assert native.lic_paths(field, 5, 1.0, sites, plan.nbytes).nbytes == plan.nbytes
    assert native.lic_paths(field, 5, 1.0, sites, 0) is None
    assert native.lic_paths(field, np.iinfo(np.intp).max, 1.0, sites, 10**7) is None


def test_unaligned_readonly_and_reversed_inputs(native):
    field = _unaligned(_field())
    texture = _unaligned(np.arange(field.size, dtype=float).reshape(field.shape))
    weights = _unaligned(np.array([0.75, 0.5, 0.25]))
    dense = native.lic_paths(field, 3, 1.0, None, 10**7)
    np.testing.assert_array_equal(
        dense.trace(texture, weights, False), native.lic_trace(field, texture, weights, 1.0, False)
    )
    sites = (texture % 37 == 0)[:, ::-1]
    sparse = native.lic_paths(field[::-1], 3, 1.0, sites, 10**7)
    np.testing.assert_array_equal(sparse.disks(), native.lic_disks(field[::-1], sites, 3, 1.0))


@pytest.mark.parametrize("value", [1, np.nan])
def test_empty_seed_sets_and_missing_field(native, value):
    field = np.full((1, 5), value, dtype=complex)
    sites = np.zeros(field.shape, dtype=bool)
    plan = native.lic_paths(field, 5, 1.0, sites, 512)
    np.testing.assert_array_equal(plan.disks(), native.lic_disks(field, sites, 5, 1.0))
    dense = native.lic_paths(field, 5, 1.0, None, 2048)
    texture = np.arange(5.0)[None, :]
    weights = np.ones(5)
    np.testing.assert_array_equal(
        dense.trace(texture, weights, False), native.lic_trace(field, texture, weights, 1.0, False)
    )


def test_path_shapes_modes_and_dimensions_are_checked(native):
    field = np.ones((4, 6), dtype=complex)
    sites = np.ones(field.shape, dtype=bool)
    texture = np.ones(field.shape)
    for args in [
        (field[0], 3, 1, None, 1024),
        (field[:0], 3, 1, None, 1024),
        (field, 0, 1, None, 1024),
        (field, 3, np.nan, None, 1024),
        (field, 3, 1.1, None, 1024),
        (field, 3, 1, sites.T, 1024),
        (field, 3, 1, sites.ravel(), 1024),
        (field, 3, 1, texture, 1024),
        (field, 3, 1, None, -1),
    ]:
        with pytest.raises((ValueError, TypeError)):
            native.lic_paths(*args)
    dense = native.lic_paths(field, 3, 1, None, 4096)
    sparse = native.lic_paths(field, 3, 1, sites, 4096)
    for data, weights in [(texture.T, np.ones(3)), (texture, np.ones((1, 3))), (texture, np.ones(2))]:
        with pytest.raises(ValueError):
            dense.trace(data, weights, False)
    with pytest.raises(ValueError):
        sparse.trace(texture, np.ones(3), True)
    with pytest.raises(ValueError):
        dense.disks()
