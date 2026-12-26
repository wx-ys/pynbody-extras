"""Check UFLIC's native pathline integration, ordered scatter and borrowed buffers."""

import numpy as np
import pytest
from native_helpers import require_native

from pynbodyext.imaging.image import unsteady_line_integral_convolution as uflic
from pynbodyext.util import deps


def kernel():
    require_native()
    from pynbodyext import _native

    return _native.lic_unsteady


def test_native_feedback_matches_reference(monkeypatch):
    run = kernel()
    calls = []

    def record(*args):
        calls.append(len(args[2]))
        return run(*args)

    rng = np.random.default_rng(335)
    u, v = rng.normal(size=(2, 9, 31, 47))
    mask = np.ones(u.shape, bool)
    mask[:, :, 18] = False
    mask[1::2, 0:12, 27:30] = False
    u[2] = v[2] = 0
    v[4, 2, 3] = np.nan
    kwargs = {"times": np.linspace(0, 6, len(u)), "step": 0.8, "mask": mask, "lifetime": 3, "seed": 19}
    monkeypatch.setattr(deps, "_native_symbol", lambda name: record if name == "lic_unsteady" else None)
    actual = uflic(u, v, **kwargs)
    assert calls == [1, 2, 3, 3, 3, 3, 3, 3]
    repeated = uflic(u, v, **kwargs)
    monkeypatch.setattr(deps, "_native_symbol", lambda name: None)
    reference = uflic(u, v, **kwargs)
    for frame, again, ref in zip(actual, repeated, reference, strict=True):
        np.testing.assert_array_equal(frame.data, again.data)
        np.testing.assert_allclose(frame.data, ref.data, atol=2e-12, rtol=2e-12)
        assert frame.ops == ref.ops


def test_native_pathline_positions_and_ordered_collisions():
    run = kernel()
    # u(t)=2t. Two RK2 half steps give x=1 and weights 3/16 at both
    # segment centres. One of the four input seeds leaves the grid.
    start = np.zeros((2, 5), complex)
    delta = np.full_like(start, 2)
    pos = np.array([0j, 0j, 4 + 0j, 1 + 1j])[::-1]
    values = np.array([0.2, 0.4, 0.1, 0.8])[::-1]
    for a in (start, delta, pos, values):
        a.flags.writeable = False
    total, weight, survivors = run(start, delta, [(pos, values)], 0.5, 2, 1)
    np.testing.assert_array_equal(survivors[0][0], [2 + 1j, 1 + 0j, 1 + 0j])
    np.testing.assert_array_equal(survivors[0][1], [0.8, 0.4, 0.2])
    np.testing.assert_allclose(weight[0], np.array([0.625, 0.375, 0, 0, 0]) * 0.75)
    np.testing.assert_allclose(total[0], weight[0] * 0.3)
    assert not np.shares_memory(survivors[0][0], pos)
    assert not np.shares_memory(survivors[0][1], values)
    assert not np.shares_memory(weight, total)
    missing = np.full_like(start, np.nan)
    total, weight, survivors = run(missing, delta, [(pos, values), (pos[:0], values[:0])], 1, 1, 2)
    assert not total.any() and not weight.any()
    assert all(not len(a) for cohort in survivors for a in cohort)


def test_parallel_scatter_preserves_seed_order_and_survivors():
    from pynbodyext.imaging.image.uflic import _scatter_reference

    run = kernel()
    y, x = np.mgrid[:96, :128]
    field = (63.5 - x) / 80 + (47.5 - y) / 80 * 1j
    delta = -field * 0.25
    seeds = [((x + 1j * y).ravel(), np.random.default_rng(102).random(x.size))]
    ref = seeds.copy()
    expected = _scatter_reference(field, delta, ref, 0.75, 4, 2)
    total, weight, survivors = run(field, delta, seeds, 0.75, 4, 2)
    again = run(field, delta, seeds, 0.75, 4, 2)
    for actual, repeat, target in zip((total, weight), again[:2], expected, strict=True):
        np.testing.assert_array_equal(actual, repeat)
        np.testing.assert_allclose(actual, target, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(survivors[0][0], ref[0][0], atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(survivors[0][1], ref[0][1])


def test_native_rejects_malformed_inputs():
    run = kernel()
    a = np.ones((3, 4), complex)
    p = np.array([0j])
    v = np.ones(1)
    seeds = [(p, v)]
    for start, delta in ((a[0], a), (a, a[:2]), (a[:0], a[:0])):
        with pytest.raises(ValueError):
            run(start, delta, seeds, 1, 1, 1)
    for dt, n, lifetime in ((0, 1, 1), (np.nan, 1, 1), (1, -1, 1), (1, 1, 0)):
        with pytest.raises(ValueError):
            run(a, a, seeds, dt, n, lifetime)
    for pos, value in ((p, v[:0]), (p[None], v), (p, v[None]), ([np.nan], v), ([-1], v), ([5 + 1j], v), (p, [np.inf])):
        with pytest.raises(ValueError):
            run(a, a, [(pos, value)], 1, 1, 1)


def test_unaligned_inputs_are_copied_safely():
    run = kernel()

    def unaligned(a):
        result = np.ndarray(a.shape, a.dtype, buffer=bytearray(a.nbytes + 1), offset=1)
        result[...] = a
        result.flags.writeable = False
        return result

    a = np.ones((3, 4), complex)
    p, v = np.array([0j]), np.array([0.3])
    total, weight, seeds = run(unaligned(a), unaligned(a * 0), [(unaligned(p), unaligned(v))], 1, 1, 1)
    np.testing.assert_array_equal(seeds[0][0], [1 + 0j])
    np.testing.assert_allclose(weight[0], [0.25, 0.25, 0, 0])
    np.testing.assert_allclose(total, weight * 0.3)
