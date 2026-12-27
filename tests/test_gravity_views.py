"""One-shot calls may borrow columns. Cached trees and public solvers keep their data."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind, base, calculate_acceleration, calculate_potential, pyn_gravity


def test_snapshot_borrows_sources_lengths_and_native_output(monkeypatch):
    sim = pynbody.new(dm=8)
    sim["pos"] = SimArray(np.arange(24.0).reshape(8, 3), "kpc")
    sim["mass"] = SimArray(np.arange(8.0), "Msol")
    points = SimArray(np.ones((5, 3)), "kpc")[::-1]
    soft = SimArray(np.arange(8.0), "kpc")
    native = base._direct_accelerations_at_points_py
    outputs = []

    def capture(pos, targets, mass, threads, smoothing, kernel):
        for actual, original in zip(
            (pos, targets, mass, smoothing), (sim["pos"], points, sim["mass"], soft), strict=True
        ):
            assert np.shares_memory(np.asarray(actual), np.asarray(original))
        outputs.append(native(pos, targets, mass, threads, smoothing, kernel))
        return outputs[-1]

    monkeypatch.setattr(base, "_direct_accelerations_at_points_py", capture)
    result = calculate_acceleration(sim, points, soft, method="direct", kernel=KernelKind.Plummer)
    assert np.shares_memory(np.asarray(result), outputs[0])
    assert result.sim is sim


def test_uniform_snapshot_softening_does_not_allocate_a_column():
    sim = pynbody.new(dm=23)
    solver, _ = pyn_gravity._prepare_gravity(sim, None, 0.25, KernelKind.Plummer, {})
    assert solver.softening.strides == (0,)
    assert not solver.softening.flags.writeable


@pytest.mark.parametrize("quantity", ["accelerations", "potentials"])
def test_persistent_solver_and_native_tree_retain_independent_sources(quantity):
    rng = np.random.default_rng(59)
    pos, mass = rng.normal(size=(32, 3)), rng.random(32)
    softening = rng.uniform(0.5, 1.0, size=len(pos))
    solver = Gravity(pos, mass, softening, kernel=KernelKind.Plummer)
    expected = getattr(solver, "direct_" + quantity)()
    pos[:] = mass[:] = softening[:] = 0
    np.testing.assert_array_equal(getattr(solver, "direct_" + quantity)(), expected)
    tree = solver.tree
    compute = getattr(tree, "compute_" + quantity)
    before = compute(0.7)
    solver.pos[:] = solver.mass[:] = 0
    np.testing.assert_array_equal(compute(0.7), before)


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f8", np.int32])
@pytest.mark.parametrize("n", [19, 512])
@pytest.mark.parametrize("quantity", ["accelerations", "potentials"])
def test_borrowed_outputs_match_dense_double(dtype, n, quantity):
    rng = np.random.default_rng(456)
    pos = (rng.normal(size=(n, 6)) * 30).astype(dtype)[::-1, 5::-2]
    mass = (rng.random(n * 2) * 3).astype(dtype)[::-2]
    eps = np.broadcast_to(np.array(1, dtype=dtype), n)
    targets = pos[::4, ::-1]
    for a in (pos, mass, targets):
        a.flags.writeable = False
    source = [pos, mass, eps, targets]
    before = [a.copy() for a in source]
    dense = [np.ascontiguousarray(a, dtype=np.float64) for a in source]

    def results(p, m, s, t):
        tree = _native.Octree(p, m, 8, 3, s, 1)
        return (
            getattr(_native, f"direct_{quantity}_py")(p, m, 2, s, 1),
            getattr(_native, f"direct_{quantity}_at_points_py")(p, t, m, 2, s, 1),
            getattr(tree, "compute_" + quantity)(0.5, 2),
            getattr(tree, quantity + "_at_points")(t, 0.5, 2),
        )

    for actual, expected in zip(results(*source), results(*dense), strict=True):
        assert actual.dtype == np.float64 and actual.flags.owndata and actual.flags.c_contiguous
        assert actual.tobytes() == expected.tobytes()
        assert all(not np.shares_memory(actual, a) for a in source)
    for a, original in zip(source, before, strict=True):
        np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("field", ["masses", "softenings"])
def test_reject_extra_scalar_column_dimensions(field):
    with pytest.raises(ValueError, match=field):
        _native.direct_potentials_py(np.ones((3, 3)), kernel=1, **{field: np.ones((3, 2))})


def test_unsafe_alignment_empty_arrays_and_default_masses():
    p = np.ndarray((4, 3), dtype="f8", buffer=bytearray(97), offset=1)
    p[:] = np.arange(12).reshape(4, 3)
    np.testing.assert_array_equal(
        _native.direct_accelerations_py(p), _native.direct_accelerations_py(p.copy(), np.ones(4))
    )
    for src, tgt in ((p[:0], p), (p, p[:0])):
        assert _native.direct_accelerations_at_points_py(src, tgt).shape == (0, 3)
        assert _native.direct_potentials_at_points_py(src, tgt).shape == (0,)


def test_snapshot_potential_wraps_output_in_place(monkeypatch):
    sim = pynbody.new(dm=2)
    sim["pos"] = SimArray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], "kpc")
    sim["mass"] = SimArray([1.0, 1.0], "Msol")
    output = np.array([-1.0, -1.0])
    monkeypatch.setattr(base, "_direct_potentials_py", lambda *args: output)
    assert np.shares_memory(np.asarray(calculate_potential(sim, method="direct")), output)


@pytest.mark.parametrize("count", [1, 2, 17, 128, 513])
@pytest.mark.parametrize("quantity", ["accelerations", "potentials"])
def test_packed_float_sources_match_double_in_target_order(count, quantity):
    rng = np.random.default_rng(30)
    p = rng.random((8192, 3), dtype=np.float32)
    m = rng.random(len(p), dtype=np.float32)
    targets = rng.random((count, 3))[::-1]
    solve = getattr(_native, f"direct_{quantity}_at_points_py")
    actual = solve(p, targets, m, 4)
    expected = solve(p.astype(float), targets, m.astype(float), 1)
    # The paired and scalar loops can contract multiply-adds differently.
    assert actual.dtype == np.float64 and actual.shape == expected.shape
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-12, equal_nan=False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("quantity", ["accelerations", "potentials"])
def test_plummer_queries_match_for_strided_masses_and_a_repeated_scalar_tail(dtype, quantity):
    rng = np.random.default_rng(771)
    pos = rng.normal(size=(512, 3)).astype(dtype)
    weights = rng.uniform(0.1, 1.3, size=1024).astype(dtype)[::2]
    points = np.vstack((pos[::4, ::-1], pos[0, ::-1]))
    # The square of this softening is inexact. The first and last targets
    # are identical, but only the first shares a source read with its neighbour.
    eps = np.full(len(pos), 0.73)
    solve = getattr(_native, f"direct_{quantity}_at_points_py")
    paired = solve(pos, points, weights.copy(), 2, eps, 0)
    strided = solve(pos, points, weights, 2, eps, 0)
    assert paired.tobytes() == strided.tobytes()
    assert paired[0].tobytes() == paired[-1].tobytes()
