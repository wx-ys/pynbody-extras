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


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("n", [3, 512])
def test_zero_mass_source_at_a_tracer_does_not_mask_other_forces(method, n):
    p = np.zeros((n, 3))
    p[-1, 0] = 2.0
    m = np.zeros(n)
    m[-1] = 8.0
    g = Gravity(p, m, leaf_capacity=n)
    evaluate = getattr(g, method + "_accelerations")
    expected = np.array([[2.0, 0, 0]])
    np.testing.assert_allclose(evaluate(p[:1]), expected)
    np.testing.assert_allclose(evaluate(p[:1], source_indices=[0]), expected)
    np.testing.assert_allclose(evaluate()[:1], expected)
    np.testing.assert_allclose(evaluate()[-1], 0)


@pytest.mark.parametrize("method", ["direct", "tree"])
def test_zero_mass_does_not_regularize_a_real_unsoftened_singularity(method):
    p = np.zeros((2, 3))
    g = Gravity(p, np.array([1.0, 0.0]))
    a = getattr(g, method + "_accelerations")()
    np.testing.assert_array_equal(a[0], 0.0)
    assert not np.isfinite(a[1]).all()


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("kernel", [KernelKind.Plummer, KernelKind.Spline])
def test_coincident_source_potential_uses_the_physical_central_limit(method, kernel):
    p = np.zeros((2, 3))
    m = np.array([2.0, 0.0])
    for h in [0.0, 0.25]:
        g = Gravity(p, m, softening=h, kernel=kernel)
        phi = getattr(g, method + "_potentials")
        central = -np.inf if not h else -(1.0 if kernel == KernelKind.Plummer else 2.8) * 2.0 / h
        np.testing.assert_allclose(phi(), [0.0, central])
        np.testing.assert_allclose(phi(p[:1]), [central])


@pytest.mark.parametrize("method", ["direct", "tree"])
@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_source_lengths_cannot_silently_change_the_force_law(method, bad):
    p = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    for quantity in ("accelerations", "potentials"):
        with pytest.raises(ValueError, match="softening"):
            g = Gravity(p, np.ones(2), softening=np.array([0.1, bad]), kernel=KernelKind.Plummer)
            getattr(g, method + "_" + quantity)()
    g = Gravity(p, np.ones(2), softening=0.25, kernel=KernelKind.Plummer)
    previous = g.tree_accelerations()
    with pytest.raises(ValueError, match="softening"):
        g.tree.set_softenings(np.array([bad, 1.0]))
    np.testing.assert_array_equal(g.tree_accelerations(), previous)


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
def test_invalid_opening_angle_is_not_an_accuracy_setting(bad):
    g = Gravity(np.eye(3), np.ones(3))
    for measure in (g.tree_potentials, g.tree_accelerations):
        with pytest.raises(ValueError, match="theta"):
            measure(theta=bad)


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


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("theta,near_mass,target", [(0.7, 0.05, [0.11, -0.11, 0.0]), (0.5, 0.1, [-0.32] * 3)])
def test_lopsided_node_opens_outside_the_geometric_guard(order, theta, near_mass, target):
    # The width passes the opening test, yet the light source is nearly as
    # far from the expansion centre as the target. At 0.7 even ax flips sign.
    p = np.array([[0.0] * 3, [1.0] * 3])
    m = np.array([near_mass, 1.0])
    x = np.array([target])
    solver = Gravity(p, m, leaf_capacity=1, multipole_order=order)
    d = p - x
    r = np.linalg.norm(d, axis=1)
    a = (m / r**3) @ d
    np.testing.assert_allclose(solver.tree_accelerations(x, theta=theta)[0], a, rtol=2e-14)
    np.testing.assert_allclose(solver.tree_potentials(x, theta=theta), -(m @ (1 / r)), rtol=2e-14)


def test_rebuilding_masses_updates_the_opening_radius_in_both_directions():
    p = np.array([[0.0] * 3, [1.0] * 3])
    x = np.array([[-0.75] * 3])
    solver = Gravity(p, np.ones(2), leaf_capacity=1, multipole_order=0)
    for m in (np.array([0.1, 1.0]), np.ones(2)):
        solver.tree.build_mass(m)
        expected = Gravity(p, m, leaf_capacity=1, multipole_order=0)
        for quantity in ("accelerations", "potentials"):
            actual = getattr(solver, f"tree_{quantity}")(x, theta=0.5)
            np.testing.assert_array_equal(actual, getattr(expected, f"tree_{quantity}")(x, theta=0.5))
            if m[0] != m[1]:
                np.testing.assert_allclose(actual, getattr(expected, f"direct_{quantity}")(x), rtol=2e-14)
            else:
                # The centred cell can use its monopole again.
                monopole = Gravity(np.array([[0.5] * 3]), np.array([2.0]))
                np.testing.assert_allclose(actual, getattr(monopole, f"direct_{quantity}")(x), rtol=2e-14)


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("h", [0.0, 1.0])
def test_potential_retains_roundoff_dipole_for_distant_translated_cells(order, h):
    # All coordinates and separations are exact, but the COM at offset + 2/3
    # is not representable. Omitting its residual dipole adds a first-order error.
    offset = 2.0**38
    p = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    m = np.array([1.0, 2.0])
    target = np.array([[4096.0, 0, 0]])
    g = Gravity(p + offset, m, h, kernel=KernelKind.Plummer, leaf_capacity=1, multipole_order=order)
    r = np.array([4096.0, 4095.0])
    expected = -(m @ (1 / np.sqrt(r**2 + h**2)))
    np.testing.assert_allclose(g.tree_potentials(target + offset, theta=0.5), expected, rtol=2e-12)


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


@pytest.mark.parametrize("order", (0, 3, 5))
def test_plummer_expansion_retains_the_mass_weighted_length_correction(order):
    # The spatial extent is negligible. At 20 lengths a midrange alone
    # biases the force on a light tracer by more than 0.1 per cent.
    p = np.array([[0.0, 0, -1e-12], [0.0, 0, 1e-12]])
    x = np.array([[0.0, 20.0, 0]])
    h = np.array([0.02, 1.0])
    m = np.array([1.0, 10.0])
    g = Gravity(p, m, h, kernel=KernelKind.Plummer, leaf_capacity=1, multipole_order=order)
    for measure in ("accelerations", "potentials"):
        ref = getattr(g, "direct_" + measure)(x)
        actual = getattr(g, "tree_" + measure)(x, theta=0.5)
        np.testing.assert_allclose(actual, ref, rtol=4e-6, atol=1e-15)


@pytest.mark.parametrize("order", [2, 3, 4, 5])
@pytest.mark.parametrize("leaf_capacity", [1, 2])
def test_nearly_uniform_lengths_converge_continuously_at_a_rounded_mass_centre(order, leaf_capacity):
    # The COM of two sources, and that of their uniform-length child, are
    # not exactly representable. A tiny length spread cannot expose a term
    # proportional to the common length times the roundoff dipole.
    offset = 2.0**38
    p = np.array([[0.0, 0, 0], [0.0, 0, 0.125], [0.0, 0, 1.0]]) + offset
    m = np.array([1.0, 2.0, 4.0])
    x = np.array([[0.0, 4.0, 0]]) + offset

    def field(h):
        g = Gravity(p, m, h, kernel=KernelKind.Plummer, leaf_capacity=leaf_capacity, multipole_order=order)
        return np.r_[g.tree_accelerations(x, theta=0.5).ravel(), g.tree_potentials(x, theta=0.5)]

    np.testing.assert_allclose(field(np.array([1.0, 1.0, 1.0 - 1e-10])), field(1.0), rtol=1e-10, atol=1e-14)


def test_mixed_plummer_position_correlation_and_mutable_tree():
    # Equal masses at opposite ends give a purely softening-induced transverse force.
    p = np.array([[0.0, 0.0, -0.4], [0.0, 0.0, 0.4]])
    x = np.array([[0.0, 20.0, 0.0]])
    h = np.array([0.2, 1.0])
    g = Gravity(p, np.ones(2), h, kernel=KernelKind.Plummer, leaf_capacity=1)
    for lengths in (h, h[::-1], np.full(2, 0.1)):
        g.tree.set_softenings(lengths)
        ref = Gravity(p, np.ones(2), lengths, kernel=KernelKind.Plummer).direct_accelerations(x)
        np.testing.assert_allclose(g.tree_accelerations(x, theta=0.5), ref, rtol=1.1e-3, atol=1e-16)
    g.tree.set_softenings(h)
    g.tree.set_kernel(1)
    np.testing.assert_allclose(
        g.tree_accelerations(x, theta=0.5), Gravity(p, np.ones(2)).direct_accelerations(x), rtol=1e-6, atol=1e-16
    )
    g.tree.set_kernel(0)
    mass = np.array([10.0, 1.0])
    g.tree.build_mass(mass)
    fresh = Gravity(p, mass, h, kernel=KernelKind.Plummer, leaf_capacity=1)
    np.testing.assert_array_equal(g.tree_accelerations(x, theta=0.5), fresh.tree_accelerations(x, theta=0.5))
    np.testing.assert_array_equal(g.tree_potentials(x, theta=0.5), fresh.tree_potentials(x, theta=0.5))


@pytest.mark.parametrize("order", range(6))
@pytest.mark.parametrize("length", [0.0, 1.3])
def test_accepted_root_matches_scalar_pair_series_at_each_derivative_order(order, length):
    # Scale all offsets from the mass centre by t. Expanding each pair in t
    # gives a scalar reference independent of the Cartesian moment tensors.
    rng = np.random.default_rng(714)
    p = rng.uniform(-1, 1, (125, 3))
    mass = 10 ** rng.uniform(-4, 3, len(p))
    points = rng.normal(size=(19, 3))
    points *= 11.0 / np.linalg.norm(points, axis=1, keepdims=True)
    center = np.average(p, axis=0, weights=mass)
    x, d = p - center, center - points
    radius2 = np.sum(d**2, axis=1)[:, None] + length**2
    a, b = 2 * (d @ x.T) / radius2, np.sum(x**2, axis=1) / radius2

    def series(power, degree):
        # Coefficients of (1 + a t + b t²)^power from its first derivative.
        previous, current = np.zeros_like(a), np.ones_like(a)
        result = current.copy()
        for k in range(1, degree + 1):
            previous, current = current, ((power + 1 - k) * a * current + (2 * power + 2 - k) * b * previous) / k
            result += current
        return radius2**power * result

    phi = -(series(-0.5, order) @ mass)
    acceleration = (series(-1.5, max(order - 1, 0)) @ mass)[:, None] * d
    if order >= 2:
        acceleration += series(-1.5, order - 2) @ (x * mass[:, None])
    solver = Gravity(p, mass, length, kernel=KernelKind.Plummer, leaf_capacity=3, multipole_order=order)
    for result, expected in (
        (solver.tree_potentials(points, theta=0.5), phi),
        (solver.tree_accelerations(points, theta=0.5), acceleration),
    ):
        assert np.max(np.abs(result - expected)) < 2e-13 * np.max(np.abs(expected))


@pytest.mark.parametrize("order", [3, 4, 5])
@pytest.mark.parametrize("law", ["newton", "uniform", "mixed"])
def test_far_force_matches_gradient_of_the_corresponding_potential_order(order, law):
    # Differentiating consumes one derivative order. Keep the whole stencil
    # in the accepted root to avoid finite differences across opening surfaces.
    rng = np.random.default_rng(710)
    p = rng.uniform(-0.2, 0.2, (65, 3))
    m = rng.uniform(0.1, 2.0, len(p))
    h = {"newton": None, "uniform": 0.3, "mixed": 0.8 + p[:, 1]}[law]
    g = Gravity(p, m, h, kernel=KernelKind.Plummer, leaf_capacity=3)
    x = np.array([[10.0, -3, 4], [-2.0, 8, 6]])
    delta = 0.003
    steps = delta * np.eye(3)
    phi = g.tree_potentials
    for t in x:
        stencil = np.concatenate([t + k * steps for k in (-2, -1, 1, 2)])
        samples = phi(stencil, theta=0.5, multipole_order=order - 1).reshape(4, 3)
        expected = np.array([-1, 8, -8, 1]) @ samples / (12 * delta)
        actual = g.tree_accelerations(t[None], theta=0.5, multipole_order=order)[0]
        np.testing.assert_allclose(actual, expected, rtol=4e-10, atol=1e-13)


@pytest.mark.parametrize("theta", [0.7, 0.5, 0.25])
def test_mixed_plummer_target_floor_bound_on_compact_sources(theta):
    # Separate length errors from spatial truncation. Put large masses near
    # both endpoints and the kink, where the shifted chord is least accurate.
    rng = np.random.default_rng(815)
    p = rng.normal(size=(127, 3)) * 1e-10
    h = np.linspace(0.02, 1.0, len(p))
    x = np.zeros((1024, 3))
    x[:, 0] = np.geomspace(2.81, 200.0, len(x))
    floor = rng.uniform(0.0, 1.1, len(x))
    for i in [0, 63, 126]:
        m = np.ones(len(p))
        m[i] *= 1e5
        g = Gravity(p, m, h, kernel=KernelKind.Plummer, leaf_capacity=3)
        ref = g.direct_accelerations(x, target_softening=floor)
        actual = g.tree_accelerations(x, theta=theta, target_softening=floor)
        scale = min(theta, 0.5) ** 4 / 32
        relative = np.linalg.norm(actual - ref, axis=1) / np.linalg.norm(ref, axis=1)
        assert np.max(relative) < scale
        ratio = g.tree_potentials(x, theta=theta) / g.direct_potentials(x)
        assert np.max(np.abs(ratio - 1)) < 0.26 * scale


@pytest.mark.parametrize("kernel", [KernelKind.No, KernelKind.Plummer, KernelKind.Spline])
@pytest.mark.parametrize("n", [511, 512, 1025])
def test_symmetric_and_threaded_self_queries_follow_the_same_force_law(kernel, n):
    rng = np.random.default_rng(512)
    p = rng.standard_normal((n, 3))
    m = rng.uniform(0.1, 2, n)
    m[::5] = 0
    h = None if kernel == KernelKind.No else rng.uniform(0.05, 1.0, n)
    g = Gravity(p, m, h, kernel=kernel)
    for solve in (g.direct_accelerations, g.direct_potentials):
        serial = solve(threads=1)
        np.testing.assert_allclose(solve(threads=3), serial, rtol=2e-13, atol=1e-12)
        if serial.ndim == 2:
            # An independent check of symmetry at the pair-loop threshold.
            force = serial * m[:, None]
            scale = np.linalg.norm(force, axis=1).sum()
            assert np.linalg.norm(force.sum(axis=0)) < 2e-14 * scale
            rows = np.arange(0, n, 11)
            ht = h[rows] if h is not None else None
            external = solve(p[rows], threads=2, source_indices=rows, target_softening=ht)
            np.testing.assert_allclose(serial[rows], external, rtol=2e-13, atol=1e-12)


@pytest.mark.parametrize("kernel", [KernelKind.Plummer, KernelKind.Spline])
@pytest.mark.parametrize("n", [1, 2, 3, 513])
def test_packed_softened_queries_share_source_reads_without_coupling_targets(kernel, n):
    rng = np.random.default_rng(746)
    p = rng.uniform(-1, 1, (257, 3))
    m = rng.uniform(0.1, 2, len(p))
    h = rng.uniform(0.05, 1.0, len(p))
    x = rng.uniform(-1, 1, (n, 3))[::-1]
    g = Gravity(p, m, h, kernel=kernel)
    for solve in (g.direct_accelerations, g.direct_potentials):
        # Individual queries also cover the odd tail of each paired batch.
        expected = np.concatenate([solve(t[None], threads=1) for t in x])
        np.testing.assert_allclose(solve(x, threads=2), expected, rtol=3e-13, atol=1e-11)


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
