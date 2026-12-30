"""The joint direct and isolated tree walks share legacy pair laws, order and target metadata."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind


@pytest.mark.parametrize("law", list(KernelKind))
@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_joint_query_preserves_the_separate_rounding_order(law, threads, dtype):
    rng = np.random.default_rng(418)
    n = 577
    x = rng.uniform(-1, 1, (n, 3)).astype(dtype)
    m = rng.uniform(0.1, 1, n).astype(dtype)
    m[3] = 0
    h = None if law is KernelKind.No else rng.uniform(0.01, 0.4, n).astype(dtype)
    g = Gravity(x, m, h, law, _borrow=True)
    q = rng.random((137, 3)).astype(dtype)
    q[9] = x[3]
    rows = np.arange(n)
    calls = [
        (None, {}),
        (q, {}),
        (q[::-1], {}),
        (x, {"source_indices": rows}),
        (x, {"source_indices": rows, "box_size": 2.0}),
    ]
    if h is not None:
        calls += [
            (x, {"source_indices": rows, "target_softening": h}),
            (x, {"source_indices": rows, "target_softening": h[::-1]}),
            (q, {"target_softening": h[: len(q)]}),
        ]
    for p, options in calls:
        a = g.direct_accelerations(p, threads, **options)
        phi = g.direct_potentials(p, threads, **options)
        box = options.pop("box_size", None)
        field = g.prepare("direct", box_size=box, threads=threads)
        for names in [("acceleration", "potential"), ("tidal", "potential", "acceleration")]:
            r = field.evaluate(p, quantities=names, **options)
            np.testing.assert_array_equal(r.acceleration, a)
            np.testing.assert_array_equal(r.potential, phi)


def test_joint_particle_query_honours_coincident_tracers_and_singular_sources():
    x = np.zeros((3, 3))
    g = Gravity(x, [1.0, 0.0, 2.0])
    for points in (None, x):
        r = g.solve(points, method="direct")
        assert np.isneginf(r.potential).all()
        assert np.isnan(r.acceleration).all()
    g = Gravity(x, [0.0, 0.0, 2.0])
    r = g.solve(method="direct")
    assert r.potential[-1] == 0
    np.testing.assert_array_equal(r.acceleration[-1], np.zeros(3))


@pytest.mark.parametrize("compensated", [False, True])
def test_native_joint_query_fills_zeros_for_empty_sources(compensated):
    phi, a, t = _native.particle_field(
        np.empty((0, 3)), np.empty(0), None, None, np.ones((4, 3)), None, None, 0.0, 1, True, 0.0, 0.0, compensated
    )
    for values in (phi, a, t):
        np.testing.assert_array_equal(values, np.zeros_like(values))


def test_worker_ceiling_is_applied_before_openmp_or_fft_allocation(monkeypatch):
    from pynbodyext.gravity import _validation

    monkeypatch.setattr(_validation.os, "cpu_count", lambda: 2)
    g = Gravity(np.eye(3), np.ones(3))
    # Inspect a small cached mesh, even with an excessive worker request.
    r = g.solve([[0.0, 0.0, 0.0]], method="pm", mesh=8, box_size=2, threads=500, fft_workers=350)
    assert r.diagnostics["threads"] == r.diagnostics["fft_workers"] == 2
    assert r.diagnostics["requested_threads"] == 500
    assert g.prepare().diagnostics["threads"] == 0


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("law", list(KernelKind))
def test_joint_tree_shares_acceptance_and_preserves_original_rows(order, law):
    rng = np.random.default_rng(813)
    n = 1153
    x = rng.normal(size=(n, 3))
    x[::4] *= 0.05
    m = rng.lognormal(0, 2, n)
    m[4::7] = 0
    h = None if law == KernelKind.No else rng.uniform(0.001, 0.045, n)
    g = Gravity(x, m, h, law, leaf_capacity=6, multipole_order=order)
    f = g.prepare("tree", theta=0.61, threads=3)
    solo = g.prepare("tree", theta=0.61, threads=1)
    ids = np.r_[np.arange(12, 57), 19, 12, -np.ones(71, dtype=np.int64)]
    q = rng.normal(size=(len(ids), 3))
    q[ids >= 0] = x[ids[ids >= 0]]
    lengths = None if h is None else rng.uniform(0.01, 0.04, len(ids))[::-1]
    for request in ({}, {"positions": q[::-1], "source_indices": ids[::-1], "target_softening": lengths}):
        ref = {name: getattr(solo.evaluate(**request, quantities=name), name) for name in ("potential", "acceleration")}
        for result in (f.evaluate(**request, quantities=("acceleration", "potential")), solo.evaluate(**request)):
            for name, expected in ref.items():
                np.testing.assert_array_equal(getattr(result, name), expected)
    full = f.evaluate()
    chunks = g.prepare("tree", theta=0.61, threads=2, block_size=129).evaluate()
    for name in ("potential", "acceleration"):
        np.testing.assert_array_equal(getattr(chunks, name), getattr(full, name))


def test_joint_tree_requires_valid_metadata_and_does_not_change_its_tidal_walk():
    g = Gravity(np.eye(3), [1.0, 2.0, 0.0], [0.1, 0.02, 0.3], KernelKind.Plummer)
    tree = g.tree
    with pytest.raises(ValueError, match="explicit positions"):
        tree.field(None, 0.5, target_softening=np.ones(3))
    with pytest.raises(ValueError, match="match target"):
        tree.field(g.pos[::-1], 0.5, source_indices=np.arange(3, dtype=np.int64))
    with pytest.raises(ValueError, match="theta"):
        tree.field(None, np.nan)
    f = g.prepare()
    full = f.evaluate(quantities=("tidal", "potential", "acceleration"))
    np.testing.assert_array_equal(f.evaluate(quantities="tidal").tidal, full.tidal)
    np.testing.assert_array_equal(f.evaluate(quantities="potential").potential, full.potential)
    np.testing.assert_array_equal(f.evaluate(quantities="acceleration").acceleration, full.acceleration)
