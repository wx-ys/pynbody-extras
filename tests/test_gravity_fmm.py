"""Dual-tree convergence, physical invariants and local error controls."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext.gravity import Gravity, KernelKind

ALL = ("potential", "acceleration", "tidal")


def _cloud(n=1152, law=KernelKind.Spline, **options):
    rng = np.random.default_rng(8271)
    x = rng.random((n, 3))
    x[: n // 2] = rng.normal([0.98, 0.36, 0.53], 0.024, (n // 2, 3))
    m = rng.lognormal(0.0, 1.2, n)
    m[4:36] = 0.0
    h = None
    if law == KernelKind.Spline:
        h = rng.uniform(0.001, 0.012, n)
    if law == KernelKind.Plummer:
        h = 0.012
    return Gravity(x, m / m.sum(), h, law, **options)


def _relative(result, ref):
    return np.array(
        [np.linalg.norm(getattr(result, key) - getattr(ref, key)) / np.linalg.norm(getattr(ref, key)) for key in ALL]
    )


def _momentum(g, a):
    return np.linalg.norm(g.mass @ a) / (g.mass @ np.linalg.norm(a, axis=1))


@pytest.mark.parametrize("law", list(KernelKind))
def test_multipole_order_convergence_and_pair_symmetry(law):
    g = _cloud(law=law)
    ref = g.solve(method="direct", quantities=ALL)
    errors = []
    for order in range(2, 6):
        f = g.prepare("fmm", multipole_order=order, theta=0.52, threads=2)
        r = f.evaluate(quantities=ALL)
        d = r.diagnostics
        assert d["symmetric_walk"] and d["l2p"] == len(g.pos)
        assert d["m2l"] > 0 and d["l2l"] > 0
        assert 0 < d["p2p"] < len(g.pos) ** 2
        assert _momentum(g, r.acceleration) < 3e-14
        errors.append(_relative(r, ref))
    np.testing.assert_array_less(errors[-1], [0.0002, 0.002, 0.005])
    np.testing.assert_array_less(errors[-1], errors[0])


@pytest.mark.parametrize(("method", "reference"), [("fmm", "direct"), ("fmmpm", "p3m"), ("fmm_ewald", "ewald")])
def test_force_open_reproduces_particle_pairs_and_softening_floors(method, reference):
    g = _cloud(95)
    options = {} if reference == "direct" else {"box_size": 1.0}
    if reference == "p3m":
        options["mesh"] = 32
    f = g.prepare(method, theta=0.0, threads=2, **options)
    check = g.prepare(reference, threads=1, **options)
    rows = np.array([9, 33, 7, 60, 7, -1, -1])
    points = g.pos[rows].copy()
    points[-2:] += [[1.0, 0.001, 0], [0.002, 0, 0]]
    for kwargs in (
        {},
        {"positions": points, "source_indices": rows, "target_softening": np.linspace(0, 0.023, len(points))},
    ):
        r = f.evaluate(quantities=ALL, **kwargs)
        expected = check.evaluate(quantities=ALL, **kwargs)
        assert r.diagnostics["m2l"] == 0
        assert r.diagnostics["symmetric_walk"] is (not kwargs)
        for name in ALL:
            np.testing.assert_allclose(getattr(r, name), getattr(expected, name), rtol=5e-11, atol=4e-10)


def test_adaptive_fmm_reduces_error_and_is_thread_reproducible():
    g = _cloud()
    opts = {"method": "fmm", "theta": 0.8, "multipole_order": 5, "quantities": ALL}
    ref = g.solve(method="direct", quantities=ALL)
    geo = g.solve(threads=1, **opts)
    tight = g.solve(threads=1, rtol=0.0001, **opts)
    other = g.solve(threads=3, rtol=0.0001, **opts)
    assert tight.diagnostics["p2p"] > geo.diagnostics["p2p"]
    np.testing.assert_array_less(_relative(tight, ref), _relative(geo, ref))
    assert _momentum(g, tight.acceleration) < 3e-14
    for name in ALL:
        np.testing.assert_array_equal(getattr(tight, name), getattr(other, name))
    target = g.pos[:100] + [0.01, 0, 0]
    alone = g.solve(target, **opts)
    scaled = g.solve(target, rtol=0.001, atol=1e-7, **opts)
    expected = g.solve(target, method="direct", quantities=ALL)
    assert _relative(scaled, expected)[1] < _relative(alone, expected)[1]


@pytest.mark.parametrize(("method", "reference"), [("fmmpm", "p3m"), ("fmm_ewald", "ewald")])
def test_periodic_far_interactions_compare_with_same_split(method, reference):
    g = _cloud(721)
    options = {"box_size": 1, "threads": 3, "quantities": ALL}
    if reference == "p3m":
        options["mesh"] = 32
    result = g.solve(method=method, theta=0.45, multipole_order=5, **options)
    ref = g.solve(method=reference, **options)
    assert result.diagnostics["m2l"] > 0
    assert _momentum(g, result.acceleration) < 3e-14
    np.testing.assert_array_less(_relative(result, ref), [0.0001, 0.001, 0.005])


def test_self_floor_blocking_coincident_and_arbitrary_targets():
    g = _cloud(512, KernelKind.No)
    h = np.linspace(0.002, 0.023, len(g.pos))
    g = Gravity(g.pos, g.mass, h, KernelKind.Plummer)
    f = g.prepare("fmm", multipole_order=4, block_size=63, theta=0.0)
    r = f.evaluate(quantities=ALL)
    assert r.diagnostics["self_query"] and not r.diagnostics["symmetric_walk"]
    assert r.diagnostics["l2p"] == len(g.pos)
    ref = g.solve(method="direct", quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(getattr(r, name), getattr(ref, name), rtol=5e-11, atol=1e-10)

    # In a singleton target leaf its own floor can dominate a whole
    # source cell even when every source length is different.
    partial = g.solve(method="fmm", multipole_order=4, block_size=63, theta=0.2, quantities=ALL)
    assert partial.diagnostics["m2l"] > 0
    np.testing.assert_array_less(_relative(partial, ref), [1e-7, 1e-6, 5e-6])

    repeated = Gravity(np.zeros((40, 3)), np.ones(40), 0.2, KernelKind.Plummer)
    r = repeated.solve(method="fmm", quantities=ALL)
    np.testing.assert_allclose(r.potential, -39.0 / 0.2)
    np.testing.assert_array_equal(r.acceleration, 0)
    q = repeated.solve([[0, 0, 0]], method="fmm")
    np.testing.assert_allclose(q.potential, -40.0 / 0.2)


def test_fmm_guards_and_empty_field():
    g = _cloud(128)
    for bad in ({"rtol": -1.0}, {"atol": np.nan}, {"multipole_order": 1}, {"box_size": 1.0}):
        with pytest.raises(ValueError):
            g.prepare("fmm", **bad)
    with pytest.raises(ValueError, match="isolated FMM"):
        g.prepare("fmmpm", rtol=0.001, box_size=1.0)
    empty = Gravity(np.empty((0, 3)), np.empty(0))
    r = empty.solve([[0, 0, 0]], method="fmm", quantities=ALL)
    np.testing.assert_equal(r.tidal, np.zeros((1, 3, 3)))
    assert g.solve(np.empty((0, 3)), method="fmm").potential.shape == (0,)


def test_mixed_plummer_cells_only_expand_with_a_common_pair_length():
    rng = np.random.default_rng(111)
    x = rng.normal(0, 0.015, (600, 3))
    m = rng.uniform(0.0, 1.0, len(x))
    h = np.linspace(0.001, 0.3, len(x))
    g = Gravity(x, m, h, KernelKind.Plummer)
    q = np.array([[0.88, 0.3, 0.01]])
    # Every nonsingleton source cell has a nonzero length spread.
    f = g.prepare("fmm", multipole_order=5, theta=0.35)
    cold = f.evaluate(q, quantities=ALL)
    assert cold.diagnostics["m2l"] == 0
    np.testing.assert_allclose(_relative(cold, g.solve(q, method="direct", quantities=ALL)), 0, atol=3e-14)
    # A target floor larger than every source length makes the interaction
    # analytic again. Check against the same tree with the common length.
    hot = f.evaluate(q, target_softening=[0.51], quantities=ALL)
    constant = Gravity(x, m, 0.51, KernelKind.Plummer).solve(
        q, method="fmm", theta=0.35, multipole_order=5, quantities=ALL
    )
    assert hot.diagnostics["m2l"] > 0 and hot.diagnostics["p2p"] == 0
    for name in ALL:
        np.testing.assert_array_equal(getattr(hot, name), getattr(constant, name))
    ref = g.solve(q, method="direct", target_softening=[0.51], quantities=ALL)
    np.testing.assert_array_less(_relative(hot, ref), [1e-7, 1e-6, 1e-5])


def test_fmm_derivative_and_repeated_mixed_target_batches():
    g = _cloud(1311)
    f = g.prepare("fmm", theta=0.35, multipole_order=5, threads=2)
    q = np.array([[2.0, 0.5, 0.15], [3.0, 1.5, -0.3]])
    r = f.evaluate(q, quantities=ALL)
    assert r.diagnostics["m2l"] and not r.diagnostics["symmetric_walk"]
    # Center the target cell at the same point on all calls. A rigid shift
    # of the expansion centre would also differentiate its truncation error.
    for i, dx in enumerate(1e-5 * np.eye(3)):
        batch = np.vstack((q[0], q[0] + dx, q[0] - dx))
        z = f.evaluate(batch, quantities=ALL)
        np.testing.assert_allclose((z.potential[2] - z.potential[1]) / 2e-5, z.acceleration[0, i], rtol=5e-8)
        np.testing.assert_allclose((z.acceleration[1] - z.acceleration[2]) / 2e-5, z.tidal[0, :, i], rtol=5e-8)
    first = f.evaluate(q, quantities=ALL)
    for name in ALL:
        np.testing.assert_array_equal(getattr(first, name), getattr(r, name))


@pytest.mark.parametrize("law", list(KernelKind))
def test_bounded_acceptance_sums_disjoint_source_budgets(law):
    rng = np.random.default_rng(71313)
    # Compact clumps give genuinely accepted pairs even with a conservative
    # global allocation. An isolated light particle probes cancellation.
    cloud = rng.normal(size=(450, 3)) * 0.018
    x = np.vstack([cloud + [-1.0, 0, 0], -cloud + [1.0, 0, 0], np.zeros((1, 3))])
    weights = rng.lognormal(0, 1, len(cloud))
    m = np.r_[weights, weights, 0.0]
    m /= m.sum()
    h = None if law == KernelKind.No else 0.007
    g = Gravity(x, m, h, law, leaf_capacity=6)
    for atol, rtol in [(1e-5, 0.0), (1e-8, 0.002)]:
        opts = {
            "method": "fmm",
            "theta": 0.85,
            "multipole_order": 5,
            "error_policy": "bounded",
            "atol": atol,
            "rtol": rtol,
        }
        for query in (None, np.vstack([np.zeros((1, 3)), x[:112] + [0.1, 0.1, 0.03]])):
            actual = g.solve(query, threads=3, **opts)
            ref = g.solve(query, method="direct", threads=1)
            d = actual.diagnostics
            assert d["acceptance"] == "bounded" and d["m2l"] > 0
            error = np.linalg.norm(actual.acceleration - ref.acceleration, axis=1)
            target = atol + rtol * np.linalg.norm(ref.acceleration, axis=1)
            assert np.all(error <= target + 3e-10)
            assert error.max() <= d["max_acceleration_bound"] + 3e-10
            if rtol == 0:
                assert d["max_acceleration_bound"] <= atol
            if query is None:
                assert _momentum(g, actual.acceleration) < 5e-14
                assert np.linalg.norm(actual.acceleration[-1]) <= atol
            serial = g.solve(query, threads=1, **opts)
            np.testing.assert_array_equal(actual.acceleration, serial.acceleration)


def test_bounded_acceptance_needs_a_budget_and_rejects_periodic_kernels():
    g = _cloud(15)
    with pytest.raises(ValueError, match="positive"):
        g.prepare("fmm", error_policy="bounded")
    with pytest.raises(ValueError, match="error_policy"):
        g.prepare("fmm", error_policy="unknown")
    with pytest.raises(ValueError, match="isolated"):
        g.prepare("fmmpm", box_size=1, error_policy="bounded", atol=1e-4)


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_tree_tides_use_the_cached_hierarchy_and_preserve_existing_fields(order):
    g = _cloud(1257)
    p = np.array([[2.0, 0.4, 0.55], [2.3, -0.43, 0.8]])
    f = g.prepare("tree", multipole_order=order, theta=0.35)
    with_tide = f.evaluate(p, quantities=ALL)
    previous = f.evaluate(p)
    assert with_tide.diagnostics["tidal_method"] == "tree"
    assert with_tide.diagnostics["m2p"] > 0
    assert with_tide.diagnostics["p2p"] < len(p) * len(g.pos)
    np.testing.assert_array_equal(with_tide.acceleration, previous.acceleration)
    np.testing.assert_array_equal(with_tide.potential, previous.potential)
    expected = g.solve(p, method="direct", quantities="tidal").tidal
    err = np.linalg.norm(with_tide.tidal - expected) / np.linalg.norm(expected)
    assert err < (0.003 if order == 5 else 0.06)


def test_optimistic_opening_at_force_cancellation_triggers_certified_repeat():
    rng = np.random.default_rng(9081)
    x = rng.normal([1.0, 0, 0], 0.07, size=(256, 3))
    mass = np.full(len(x), 1 / len(x))
    q = np.zeros((1, 3))
    # Balance the exact field of an asymmetric cloud with one point.
    vector = Gravity(x, mass).direct_accelerations(q)[0]
    force = np.linalg.norm(vector)
    g = Gravity(np.vstack([x, -vector / force]), np.r_[mass, force], leaf_capacity=4)
    result = g.solve(q, method="fmm", theta=0.6, multipole_order=5, rtol=0.05, error_policy="bounded")
    assert result.diagnostics["refinements"] == 1
    assert result.diagnostics["m2l"] > 0
    assert result.diagnostics["max_acceleration_bound"] == 0.0
    assert np.linalg.norm(result.acceleration) < 1e-13


@pytest.mark.parametrize(("method", "reference"), [("fmm_ewald", "ewald"), ("fmmpm", "p3m")])
def test_periodic_translation_keeps_the_same_receivers_and_batching_converges(method, reference):
    # Integer translations of dyadic positions do not lose any bits.
    # Changing the batch at the same time would change the receiver tree.
    rng = np.random.default_rng(375)
    q = rng.random((80, 3))
    q[:32] = rng.normal([0.04, 0.36, 0.53], 0.02, (32, 3))
    q = np.rint(q * 2**18) / 2**18
    offsets = rng.integers(-3, 4, q.shape)
    g = _cloud(1280)
    options = {"box_size": 1.0, "threads": 2}
    if reference == "p3m":
        options.update(mesh=32, assignment="pcs")
    field = g.prepare(method, theta=0.32, multipole_order=5, **options)
    result = field.evaluate(q, quantities=ALL)
    moved = field.evaluate(q + offsets, quantities=ALL)
    assert result.diagnostics["m2l"] > 0
    assert result.diagnostics["m2l"] == moved.diagnostics["m2l"]
    for k in ALL:
        np.testing.assert_allclose(getattr(result, k), getattr(moved, k), rtol=5e-13, atol=5e-11)

    # Regrouping the same targets can change local centres. Compare
    # each partition to the matched particle law at the same split.
    ref = g.solve(q, method=reference, quantities=ALL, **options)
    changed = g.solve(q, method=method, theta=0.32, multipole_order=5, block_size=17, quantities=ALL, **options)
    for v in result, changed:
        np.testing.assert_array_less(_relative(v, ref), [0.0001, 0.001, 0.005])

    # Singleton receivers keep each expansion centre fixed even when
    # the position occurs in a longer list in a different place.
    single = g.prepare(method, theta=0.32, multipole_order=5, block_size=1, **options)
    a = single.evaluate(q[:6], quantities=ALL)
    b = single.evaluate(q[[2, 4, 0]], quantities=ALL)
    for k in ALL:
        np.testing.assert_array_equal(getattr(a, k)[[2, 4, 0]], getattr(b, k))


@pytest.mark.parametrize(("method", "reference"), [("fmm", "direct"), ("fmm_ewald", "ewald"), ("fmmpm", "p3m")])
def test_external_leaf_capacity_reuses_sources_and_keeps_mutual_self_results(method, reference):
    rng = np.random.default_rng(214)
    g = _cloud(512)
    rows = np.r_[np.arange(12), 9, -np.ones(51, dtype=np.int64)]
    points = rng.random((len(rows), 3))
    points[rows >= 0] = g.pos[rows[rows >= 0]]
    kw = {
        "positions": points,
        "quantities": ALL,
        "source_indices": rows,
        "target_softening": rng.uniform(0.001, 0.02, len(rows)),
    }
    options = {} if method == "fmm" else {"box_size": 1.0}
    if reference == "p3m":
        options.update(mesh=32, assignment="pcs")
    ref = g.solve(method=reference, **kw, **options)
    settings = dict(theta=0.32, multipole_order=5, leaf_capacity=9, threads=2, **options)
    base = g.prepare(method, **settings)
    tight = g.prepare(method, target_leaf_capacity=1, **settings)
    r0, r1 = base.evaluate(**kw), tight.evaluate(**kw)
    assert r0.diagnostics["target_leaf_capacity"] == r1.diagnostics["leaf_capacity"] == 9
    assert r1.diagnostics["target_leaf_capacity"] == 1
    assert r1.diagnostics["l2l"] > r0.diagnostics["l2l"]
    assert r1.diagnostics["l2p"] == len(rows)
    for result in r0, r1:
        np.testing.assert_array_less(_relative(result, ref), [0.0001, 0.001, 0.005])
    a, b = base.evaluate(quantities=ALL), tight.evaluate(quantities=ALL)
    assert b.diagnostics["target_leaf_capacity"] == 9
    assert b.diagnostics["symmetric_walk"]
    again = tight.evaluate(**kw)
    for name in ALL:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        np.testing.assert_array_equal(getattr(r1, name), getattr(again, name))


def test_target_leaf_capacity_is_per_external_batch_and_is_validated():
    g = _cloud(416, multipole_order=5)
    for invalid in (False, 0, -1, 0.5, 2**32):
        with pytest.raises(ValueError, match="target_leaf_capacity"):
            g.prepare("fmm", target_leaf_capacity=invalid)
    for method in "tree", "direct", "treepm", "ewald":
        options = {"box_size": 1.0} if method in ("ewald", "treepm") else {}
        with pytest.raises(ValueError, match="target_leaf_capacity"):
            g.prepare(method, target_leaf_capacity=1, **options)
    field = g.prepare("fmm", target_leaf_capacity=np.int64(2), block_size=100, theta=0.4, multipole_order=5)
    other = g.prepare("fmm", leaf_capacity=8, multipole_order=5)
    assert field.backend.tree is other.backend.tree
    r = field.evaluate(quantities=ALL)
    assert r.diagnostics["target_leaf_capacity"] == 2
    assert r.diagnostics["self_query"] and not r.diagnostics["symmetric_walk"]
    assert r.diagnostics["l2p"] == len(g.pos)
    ref = g.solve(method="direct", quantities=ALL)
    np.testing.assert_array_less(_relative(r, ref), [0.0002, 0.002, 0.01])
