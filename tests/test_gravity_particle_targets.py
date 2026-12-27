"""Row-aware queries must agree with the corresponding self-gravity rows."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext.gravity import Gravity, KernelKind


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("kernel", [KernelKind.Plummer, KernelKind.Spline])
def test_particle_target_order_and_pair_lengths(method, kernel):
    rng = np.random.default_rng(731)
    pos = rng.normal(size=(513, 3))
    h = rng.uniform(0.01, 1.5, len(pos))
    solver = Gravity(pos, rng.uniform(0.1, 20, len(pos)), softening=h, kernel=kernel)
    rows = np.array([2, 1, 7, 38, 0, 38])[::-1]
    fn = getattr(solver, method + "_accelerations")
    actual = fn(pos[rows], target_softening=h[rows], source_indices=rows, threads=2)
    np.testing.assert_allclose(actual, fn(threads=1)[rows], rtol=2e-13, atol=1e-12)


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_mixed_targets_open_an_overlapping_root_and_apply_max_softening(method):
    pos = np.array([[0.0] * 3, [1.0] * 3])
    g = Gravity(pos, np.array([0.5, 6.0]), 0.2, kernel=KernelKind.Plummer, leaf_capacity=1)
    targets = np.array([[0.0] * 3, [2.0] * 3])
    a = getattr(g, method + "_accelerations")(targets, source_indices=[0, -1], target_softening=[0.1, 2.0])
    np.testing.assert_allclose(a[0], 6 / (3 + 0.2**2) ** 1.5)
    np.testing.assert_allclose(a[1], -1 / 16**1.5 - 6 / 7**1.5)


def test_direct_minimum_image_with_explicit_target_rows():
    pos = np.array([[4.9, 0, 0], [-4.9, 0, 0]])
    solver = Gravity(pos, np.array([1.0, 2.0]))
    answer = solver.direct_accelerations(pos, source_indices=[0, 1], box_size=10.0)
    np.testing.assert_allclose(answer, [[50, 0, 0], [-25, 0, 0]])


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("indices", [[-2], [1], [0, 1], [0.5], [True], [2**64 - 1]])
def test_invalid_exclusion_cannot_skip_a_different_source(method, indices):
    pos = np.array([[1.0, 0, 0], [0.0, 0, 0]])
    solver = Gravity(pos, np.ones(2))
    with pytest.raises(ValueError, match="source_indices"):
        getattr(solver, method + "_accelerations")(pos[:1], source_indices=indices)


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_mixed_boolean_row_and_masked_lengths_are_not_silently_promoted(method):
    points = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    solver = Gravity(points, np.ones(2), kernel=KernelKind.Plummer)
    run = getattr(solver, method + "_accelerations")
    for bad in ([False, 1], np.ma.array([0, 1], mask=[False, True]), np.array([0, 2**64 - 1], dtype=np.uint64)):
        with pytest.raises(ValueError, match="source_indices"):
            run(points, source_indices=bad)
    for bad in (
        [-1.0, 0.0],
        [0.0, np.inf],
        [0.0, np.nan],
        [0.1],
        0.5,
        [1, False],
        np.ma.array([1.0, 1.0], mask=[0, 1]),
    ):
        with pytest.raises(ValueError, match="target_softening"):
            run(points, target_softening=bad)
    with pytest.raises(ValueError, match="explicit positions"):
        run(source_indices=[0, 1])


@pytest.mark.parametrize("kernel", [KernelKind.Plummer, KernelKind.Spline])
@pytest.mark.parametrize("order", [0, 3, 5])
def test_target_only_softening_opens_an_otherwise_accepted_cell(kernel, order):
    rng = np.random.default_rng(5)
    pos = rng.normal(size=(93, 3))
    solver = Gravity(pos, np.ones(93), kernel=kernel, leaf_capacity=1, multipole_order=order)
    target = np.array([[50.0, 0, 0]])
    lengths = np.array([100.0])
    a = solver.tree_accelerations(target, theta=0.8, target_softening=lengths)
    ref = solver.direct_accelerations(target, target_softening=lengths)
    np.testing.assert_allclose(a, ref, rtol=2e-13)
    assert np.linalg.norm(a) < np.linalg.norm(solver.direct_accelerations(target)) * 0.85


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_native_boundary_rejects_misaligned_or_non_native_row_buffers(method):
    from pynbodyext import _native

    p = np.arange(12.0).reshape(4, 3)
    solver = Gravity(p, np.ones(len(p)), kernel=KernelKind.Plummer)

    def measure(rows):
        if method == "direct":
            return _native.direct_accelerations_at_points_py(p, p, source_indices=rows)
        return solver.tree.accelerations_at_points(p, 0.5, source_indices=rows)

    unaligned = np.ndarray((4,), dtype=np.int64, buffer=bytearray(33), offset=1)
    unaligned[:] = np.arange(4)
    for rows in (
        np.arange(4, dtype=np.int32),
        unaligned,
        np.arange(8, dtype=np.int64)[::2],
        np.arange(4, dtype=np.dtype("i8").newbyteorder("S")),
    ):
        with pytest.raises(ValueError, match="source_indices"):
            measure(rows)


def test_direct_half_box_tie_retains_opposite_pair_forces():
    p = np.array([[0.0, 1, 2], [5.0, 1, 2]])
    masses = np.array([3.0, 7.0])
    a = Gravity(p, masses).direct_accelerations(p, source_indices=[0, 1], box_size=10.0)
    np.testing.assert_allclose([abs(a[0, 0]), abs(a[1, 0])], [7 / 25, 3 / 25])
    np.testing.assert_allclose(masses @ a, 0, atol=5e-16)


@pytest.mark.parametrize("order", [0, 2, 3, 4, 5])
@pytest.mark.parametrize("metadata", [{"source_indices": [-1]}, {"target_softening": [0.02]}])
def test_external_particle_in_a_corner_opens_its_own_path_without_skipping_a_neighbour(order, metadata):
    # The distant massive corner makes the root pass the centre-of-mass test.
    # The near source is a distinct row and dominates the actual acceleration.
    pos = np.array([[0.0] * 3, [1.0] * 3])
    target = np.array([[0.01, 0, 0]])
    solver = Gravity(pos, np.array([0.01, 1.0]), kernel=KernelKind.Plummer, leaf_capacity=1, multipole_order=order)
    expected = solver.direct_accelerations(target, **metadata)
    assert expected[0, 0] < -1
    actual = solver.tree_accelerations(target, theta=0.7, **metadata)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("order", [0, 3, 5])
def test_near_corner_protection_is_shared_by_external_force_and_potential(order):
    pos = np.array([[0.0] * 3, [1.0] * 3])
    target = np.array([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]])
    solver = Gravity(pos, np.array([0.01, 1.0]), leaf_capacity=1, multipole_order=order)
    np.testing.assert_allclose(solver.tree_potentials(target, theta=0.7), solver.direct_potentials(target))
    np.testing.assert_allclose(solver.tree_accelerations(target, theta=0.7), solver.direct_accelerations(target))


def test_spline_acceleration_against_enclosed_mass_on_both_sides_of_kernel_breaks():
    # Independently integrate the normalized cubic density over spherical shells.
    # Four quadrature nodes per piece are enough for the degree-five integrand.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    q = np.array([0.01, 0.49, 0.5, 0.51, 0.99, 1.0, 1.01, 2.0])
    enclosed = np.zeros_like(q)
    for lo, hi in ((0.0, 0.5), (0.5, 1.0)):
        width = np.clip(q - lo, 0.0, hi - lo)
        r = lo + width[:, None] * (nodes + 1) / 2
        density = 1 - 6 * r**2 + 6 * r**3 if lo == 0 else 2 * (1 - r) ** 3
        enclosed += 16 * width * ((density * r**2) @ weights)
    np.testing.assert_allclose(enclosed[q >= 1], 1.0)
    target_h = np.linspace(0.2, 2, len(q))
    separation = q * np.maximum(0.7, target_h)
    points = separation[:, None] * np.array([0, 1, 0])
    solver = Gravity(np.zeros((1, 3)), np.array([3.0]), softening=0.7, kernel=KernelKind.Spline)
    expected = (-3 * enclosed / separation**2)[:, None] * np.array([0, 1, 0])
    for solve in (solver.direct_accelerations, solver.tree_accelerations):
        np.testing.assert_allclose(solve(points, target_softening=target_h), expected, rtol=2e-13)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_plummer_far_field_retains_a_common_pair_length(order):
    # An arbitrarily compact source still has a softened field outside 2.8 h.
    p = np.array([[0.0, 0.0, -1e-7], [0.0, 0.0, 1e-7]])
    targets = np.array([[0, 2.81, 0], [1, 4, 2.0]])
    delta = p[None, :, :] - targets[:, None, :]
    r2 = np.sum(delta**2, axis=-1) + 1
    expected_a = np.sum(delta / r2[:, :, None] ** 1.5, axis=1)
    expected_p = -np.sum(r2**-0.5, axis=1)
    for source, target in [(1.0, None), (None, [1.0, 1.0]), (np.array([0.3, 1.0]), [1.0, 1.0])]:
        solver = Gravity(
            p, np.ones(2), softening=source, kernel=KernelKind.Plummer, multipole_order=order, leaf_capacity=1
        )
        for theta in (0.7, 0.001):
            a = solver.tree_accelerations(targets, theta=theta, target_softening=target)
            np.testing.assert_allclose(a, expected_a, rtol=5e-14, atol=1e-15)
            if target is None:
                np.testing.assert_allclose(solver.tree_potentials(targets, theta=theta), expected_p, rtol=5e-14)


@pytest.mark.parametrize("order", [0, 3, 5])
def test_mixed_plummer_lengths_resolve_the_spread_even_for_a_tiny_cell(order):
    p = np.array([[0.0, 0, -1e-7], [0.0, 0, 1e-7]])
    solver = Gravity(
        p,
        np.array([1.0, 4.0]),
        softening=np.array([0.2, 1.0]),
        kernel=KernelKind.Plummer,
        multipole_order=order,
        leaf_capacity=1,
    )
    t = np.array([[0.0, 3.0, 0], [0.0, 20.0, 0]])
    for theta in (0.5, 0.25, 0.1):
        # Only the length substitution matters in the limit of a pointlike cell.
        eps = theta**4 / 32
        for h in (None, [0.63, 0.63]):
            actual = solver.tree_accelerations(t, theta=theta, target_softening=h)
            ref = solver.direct_accelerations(t, target_softening=h)
            rel = np.linalg.norm(actual - ref, axis=1) / np.linalg.norm(ref, axis=1)
            assert rel[0] < 1e-13
            assert rel[1] <= (1 + eps) ** 1.5 - 1 + 1e-13
        np.testing.assert_allclose(
            solver.tree_potentials(t, theta=theta), solver.direct_potentials(t), rtol=np.sqrt(1 + eps) - 1, atol=1e-15
        )


@pytest.mark.parametrize("order", [0, 3, 5])
def test_spline_node_must_clear_the_support_on_its_near_side(order):
    p = np.array([[-0.45, 0.0, 0.0], [0.45, 0.0, 0.0]])
    t = np.array([[-1.3, 0.0, 0.0]])
    # The centre of mass is at d = 1.45, the near particle at d = 0.85.
    for source, target in [(1.4, None), (None, [1.4])]:
        solver = Gravity(
            p, np.array([1.0, 2.0]), softening=source, kernel=KernelKind.Spline, multipole_order=order, leaf_capacity=1
        )
        exact = solver.direct_accelerations(t, target_softening=target)
        actual = solver.tree_accelerations(t, theta=0.7, target_softening=target)
        np.testing.assert_allclose(actual, exact, rtol=1e-13)
        if target is None:
            np.testing.assert_allclose(solver.tree_potentials(t, theta=0.7), solver.direct_potentials(t), rtol=1e-13)
