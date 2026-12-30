"""Screened tree integration, including multipole and boundary paths."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext.gravity import Gravity, KernelKind

ALL = ("potential", "acceleration", "tidal")
WALKS = [("treepm", "p3m"), ("tree_ewald", "ewald")]


@pytest.mark.parametrize(("method", "reference"), WALKS)
@pytest.mark.parametrize("law", list(KernelKind))
def test_open_tree_agrees_with_pair_sum_for_wrapped_charts(method, reference, law):
    rng = np.random.default_rng(126)
    x = rng.uniform(-3, 3, (102, 3))
    x[0], x[1] = [0.999, 0, 0], [1.002, 0, 0]
    m = rng.uniform(0.01, 0.2, len(x))
    m[2:12] = 0
    h = None
    if law == KernelKind.Plummer:
        h = np.full(len(x), 0.023)
    if law == KernelKind.Spline:
        h = rng.uniform(0.01, 0.08, len(x))
    g = Gravity(x, m, h, law, leaf_capacity=3)
    options = {"box_size": 1, "threads": 2}
    if reference == "p3m":
        options.update(mesh=32)
    check = g.prepare(reference, **options)
    walk = g.prepare(method, theta=0, block_size=29, **options)
    rows = np.array([45, 1, 13, 1, -1])
    points = x[rows].copy()
    points[-1] += [0.009, 0, -2]
    for query in (
        {},
        {"positions": points, "source_indices": rows, "target_softening": None if h is None else h[rows]},
    ):
        actual = walk.evaluate(quantities=ALL, **query)
        ref = check.evaluate(quantities=ALL, **query)
        assert actual.diagnostics["m2p"] == 0
        assert actual.diagnostics["p2p"] > 0
        for key in ALL:
            np.testing.assert_allclose(getattr(actual, key), getattr(ref, key), rtol=3e-10, atol=2e-10)


def _cloud(law=KernelKind.No):
    rng = np.random.default_rng(1321)
    x = rng.normal(0, 0.003, (1537, 3)) + [0.98, 0.4, 0.54]
    m = rng.lognormal(0.0, 0.6, len(x))
    h = None if law == KernelKind.No else 0.008
    return Gravity(x, m / m.sum(), h, law, leaf_capacity=8)


@pytest.mark.parametrize(("method", "reference"), WALKS)
@pytest.mark.parametrize("law", list(KernelKind))
def test_far_cells_use_screened_derivatives_and_converge(method, reference, law):
    g = _cloud(law)
    options = {"box_size": 1, "threads": 2}
    if reference == "p3m":
        options.update(mesh=40, assignment="pcs")
    p = np.array([[0.04, 0.413, 0.55], [0.035, 0.384, 0.517], [0.932, 0.442, 0.499]])
    ref = g.solve(p, method=reference, quantities=ALL, **options)
    low = g.solve(p, method=method, theta=0.42, multipole_order=2, quantities=ALL, **options)
    field = g.prepare(method, theta=0.42, multipole_order=5, **options)
    high = field.evaluate(p, quantities=ALL)
    assert high.diagnostics["m2p"] > 0
    errors = []
    for key in ALL:
        norm = np.linalg.norm(getattr(ref, key))
        err = np.linalg.norm(getattr(high, key) - getattr(ref, key)) / norm
        errors.append(err)
        assert err < np.linalg.norm(getattr(low, key) - getattr(ref, key)) / norm
    np.testing.assert_array_less(errors, [1e-5, 1e-4, 1e-3])
    again = field.evaluate(p + [2, -3, 0], quantities=ALL)
    assert again.diagnostics["m2p"] == high.diagnostics["m2p"]
    for key in ALL:
        np.testing.assert_allclose(getattr(high, key), getattr(again, key), atol=3e-10, rtol=1e-11)


def test_tree_ewald_gradient_of_far_potential_uses_the_same_moments():
    g = _cloud()
    f = g.prepare("tree_ewald", box_size=1, multipole_order=5, theta=0.44)
    p = np.array([[0.05, 0.43, 0.53]])
    result = f.evaluate(p)
    assert result.diagnostics["m2p"] > 0
    for i, dx in enumerate(2.0e-7 * np.eye(3)):
        left = f.evaluate(p - dx)
        right = f.evaluate(p + dx)
        np.testing.assert_allclose((left.potential - right.potential) / 4e-7, result.acceleration[:, i], rtol=1e-8)


def test_treepm_reuses_the_source_tree_and_reports_local_counts():
    rng = np.random.default_rng(916)
    x = rng.random((1024, 3))
    g = Gravity(x, np.ones(len(x)), leaf_capacity=4)
    constructor = {"box_size": 1, "mesh": 32, "theta": 0.42}
    field = g.prepare("treepm", threads=2, **constructor)
    assert field.backend.hierarchy.tree is g.tree
    once = field.evaluate()
    again = field.evaluate()
    assert again.diagnostics["p2p"] == once.diagnostics["p2p"]
    assert "p2p" not in field.diagnostics
    single = g.solve(method="treepm", threads=1, block_size=71, **constructor)
    assert single.diagnostics["p2p"] == once.diagnostics["p2p"]
    np.testing.assert_allclose(single.acceleration, once.acceleration, rtol=1e-13)
    with pytest.raises(ValueError, match="multipole_order"):
        g.prepare("treepm", multipole_order=1, **constructor)


@pytest.mark.parametrize("method", ["tree", "tree_ewald", "treepm"])
def test_full_point_walk_matches_unsorted_and_blocked_queries(method):
    rng = np.random.default_rng(2430)
    n = 1061
    x = rng.random((n, 3))
    x[3::4] *= 0.09
    m = rng.lognormal(size=n) / n
    m[2::11] = 0
    h = rng.uniform(0.01, 0.02, n)
    g = Gravity(x, m, h, KernelKind.Spline, leaf_capacity=4, multipole_order=4)
    options = {} if method == "tree" else {"box_size": 1}
    if method == "treepm":
        options.update(mesh=48, fft_workers=1)
    f = g.prepare(method, threads=3, **options)
    full = f.evaluate(quantities=ALL)
    rows = rng.permutation(n)
    shuffled = f.evaluate(x[rows], source_indices=rows, target_softening=h[rows], quantities=ALL)
    split = g.prepare(method, threads=1, block_size=173, **options).evaluate(quantities=ALL)
    for name in ALL:
        np.testing.assert_array_equal(getattr(full, name), getattr(split, name))
        np.testing.assert_array_equal(getattr(full, name)[rows], getattr(shuffled, name))
    for counter in ("m2p", "p2p"):
        assert full.diagnostics[counter] == split.diagnostics[counter] == shuffled.diagnostics[counter]


@pytest.mark.parametrize("dual", [False, True])
def test_native_walk_requires_particle_identity_and_pair_lengths_for_self(dual):
    from pynbodyext import _native

    x = np.eye(3)
    h = np.array([0.1, 0.2, 0.3])
    g = Gravity(x, [1, 2, 3], h, KernelKind.Spline)

    def walk(ix, lengths, self):
        return _native.walk_field(
            g.tree, x[ix], ix, lengths, 1, False, 0.5, 0.0, 0.0, 0.0, False, dual, self, 0.0, 0.0, False
        )[0]

    rows = np.arange(3, dtype=np.int64)
    reverse = rows[::-1].copy()
    own = walk(rows, h, True)
    external = walk(reverse, h[reverse], False)
    for a, b in zip(own, external, strict=True):
        np.testing.assert_array_equal(a[::-1], b)
    for ix, lengths in [(reverse, h[reverse]), (rows[:-1], h[:-1]), (rows, None), (rows, h * 2)]:
        with pytest.raises(ValueError, match="Self query"):
            walk(ix, lengths, True)
