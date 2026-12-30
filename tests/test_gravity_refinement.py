"""Guarded, symmetric local mesh refinement on top of the full periodic field."""

import numpy as np
import pynbody
import pytest
from native_helpers import require_native
from pynbody.array import SimArray

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind, MeshRefinement, calculate_gravity

ALL = ("potential", "acceleration", "tidal")
CENTRE = np.array([0.98, 0.45, 0.5])
PATCH = MeshRefinement(CENTRE, width=0.24, mesh=48)


def _data(law):
    rng = np.random.default_rng(1762)
    x = rng.random((421, 3))
    x[:250] = np.remainder(rng.normal(CENTRE, 0.028, (250, 3)), 1.0)
    # Place real particles in the transition and exactly on both faces.
    x[250:282] = CENTRE + rng.uniform(-0.06, 0.06, (32, 3))
    x[250:282, 0] = CENTRE[0] + np.linspace(0.096, 0.12, 32)
    x[282:314] = 2 * CENTRE - x[250:282]
    m = rng.lognormal(0.0, 0.7, len(x))
    h = None
    if law == KernelKind.Spline:
        h = rng.uniform(0.001, 0.021, len(x))
    if law == KernelKind.Plummer:
        h = 0.014
    return Gravity(x, m / m.sum(), h, law)


@pytest.mark.parametrize("law", list(KernelKind))
def test_seam_and_transition_are_consistent_with_ewald_and_momentum(law):
    g = _data(law)
    ref = g.solve(method="ewald", box_size=1.0, quantities=ALL, threads=2)
    field = g.prepare("p3m", box_size=1.0, mesh=40, refinement=PATCH, assignment="pcs", interlace=True, threads=2)
    result = field.evaluate(quantities=ALL)
    info = result.diagnostics
    assert 0 < info["refinement_sources"] == info["refinement_targets"] < len(g.pos)
    assert info["refinement_box"] - info["refinement_width"] == pytest.approx(info["cutoff"])
    assert 0 < info["refinement_cutoff"] < info["cutoff"]
    for name, tol in zip(ALL, [1.0e-4, 2.0e-4, 8.0e-4], strict=True):
        y = getattr(result, name)
        z = getattr(ref, name)
        assert np.linalg.norm(y - z) < tol * np.linalg.norm(z)
        assert np.linalg.norm(y[250:314] - z[250:314]) < tol * np.linalg.norm(z[250:314])
    net = np.linalg.norm(g.mass @ result.acceleration)
    assert net < 5.0e-14 * (g.mass @ np.linalg.norm(result.acceleration, axis=1))
    rows = np.array([0, 255, 263, 271, 298, 315, 364, 417, 0])
    h = None if g.softening is None else g.softening[rows]
    picked = field.evaluate(g.pos[rows], source_indices=rows, target_softening=h, quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(getattr(picked, name), getattr(result, name)[rows], rtol=1.0e-12, atol=1.0e-11)


@pytest.mark.parametrize("offset", [0.0, 0.09, 0.0999])
def test_refinement_restores_finite_self_and_difference_zero_mode(offset):
    g = Gravity([[offset, 0.0, 0.0]], [1.0])
    patch = MeshRefinement([0.0, 0.0, 0.0], width=0.2, mesh=40)
    ref = g.solve(method="ewald", box_size=1.0, quantities=ALL)
    r = g.solve(method="p3m", box_size=1.0, mesh=32, refinement=patch, quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(getattr(r, name), getattr(ref, name), atol=5.0e-9, rtol=0.0)


def test_refined_arbitrary_points_blocking_shifts_and_transition_gradient():
    g = _data(KernelKind.Spline)
    rng = np.random.default_rng(63)
    q = np.vstack([CENTRE + rng.normal(0, 0.025, (27, 3)), rng.random((22, 3))])
    q[0:3] = CENTRE + np.array([[0.096, 0.0, 0.0], [0.108, 0.0, 0.0], [0.12, 0.0, 0.0]])
    settings = {
        "method": "p3m",
        "box_size": 1.0,
        "mesh": 48,
        "assignment": "pcs",
        "interlace": True,
        "refinement": PATCH,
    }
    f = g.prepare(block_size=11, threads=2, **settings)
    out = f.evaluate(q)
    repeated = g.solve(q + [2.0, -3.0, 1.0], threads=1, **settings)
    # The third probe is on the face where the refinement weight vanishes.
    inside = np.max(np.abs(np.remainder(q - CENTRE + 0.5, 1.0) - 0.5), axis=1) < PATCH.width / 2
    assert not inside[2]
    assert out.diagnostics["refinement_targets"] == np.count_nonzero(inside)
    np.testing.assert_allclose(out.potential, repeated.potential, rtol=3e-12, atol=1.0e-12)
    np.testing.assert_allclose(out.acceleration, repeated.acceleration, rtol=2e-10, atol=5e-9)
    ref = g.solve(q, method="ewald", box_size=1)
    norm = np.linalg.norm(ref.acceleration, axis=1)
    error = np.linalg.norm(out.acceleration - ref.acceleration, axis=1)
    assert np.quantile(error / norm, 0.99) < 0.001
    d = np.array([2e-6, 0.0, 0.0])
    derivative = (f.evaluate(q[:3] - d).potential - f.evaluate(q[:3] + d).potential) / (2 * d[0])
    np.testing.assert_allclose(derivative, out.acceleration[:3, 0], rtol=0.005)


def test_comoving_snapshot_patch_and_parent_use_the_same_units():
    sim = pynbody.new(dm=3)
    sim["pos"][:] = [[0.99, 0.0, 0.0], [0.05, 0.0, 0.0], [0.45, 0.3, 0.2]]
    sim["mass"][:] = [1.0, 2.0, 3.0]
    sim["pos"].units = "kpc a h^-1"
    sim["mass"].units = "Msol"
    sim.properties.update(a=0.5, h=0.25)
    patch = MeshRefinement(SimArray([2.0, 0.0, 0.0], "kpc"), SimArray(0.4, "kpc"), mesh=42)
    r = calculate_gravity(sim, method="p3m", box_size=SimArray(2.0, "kpc"), refinement=patch, mesh=32)
    assert r.diagnostics["refinement_centre"] == (1.0, 0.0, 0.0)
    assert r.diagnostics["refinement_width"] == 0.2
    assert r.diagnostics["refinement_sources"] == 2
    ref = calculate_gravity(sim, method="ewald", box_size=1.0)
    native = MeshRefinement([1.0, 0.0, 0.0], 0.2, 42)
    raw = calculate_gravity(sim, method="p3m", box_size=1.0, refinement=native, mesh=32)
    for name in ("potential", "acceleration"):
        np.testing.assert_array_equal(getattr(raw, name), getattr(r, name))
    # Keep the original coarse TSC grid as a discretization control.
    coarse = np.asarray(r.potential)
    exact = np.asarray(ref.potential)
    assert np.linalg.norm(coarse - exact) < 0.003 * np.linalg.norm(exact)
    fine = calculate_gravity(
        sim, method="p3m", box_size=SimArray(2.0, "kpc"), refinement=patch, mesh=32, assignment="pcs", interlace=True
    )
    np.testing.assert_allclose(np.asarray(fine.potential), exact, rtol=0.003, atol=0)
    assert np.linalg.norm(np.asarray(fine.potential) - exact) < np.linalg.norm(coarse - exact)


def test_patch_requires_two_resolved_meshes_and_combined_memory():
    g = Gravity([[0.1, 0.2, 0.3]], [1.0])
    good = MeshRefinement([0.1, 0.2, 0.3], 0.2, 40)
    with pytest.raises(ValueError, match="p3m"):
        g.prepare("treepm", box_size=1.0, refinement=good)
    for patch in [
        MeshRefinement([1, 2], 0.2, 40),
        MeshRefinement([0.1, 0.2, 0.3], 0.8, 40),
        MeshRefinement([0.0, 0.0, 0.0], 0.1, 40),
        MeshRefinement([0.1, 0.2, 0.3], 0.2, 12),
    ]:
        with pytest.raises(ValueError, match="refinement"):
            g.prepare("p3m", box_size=1.0, mesh=32, refinement=patch)
    with pytest.raises(TypeError, match="MeshRefinement"):
        g.prepare("p3m", box_size=1.0, mesh=32, refinement=True)
    with pytest.raises(MemoryError, match="Combined"):
        g.prepare("p3m", box_size=1.0, mesh=32, refinement=good, max_mesh_bytes=8_000_000)
    field = g.prepare("p3m", box_size=1.0, mesh=32, refinement=good, max_mesh_bytes=10_000_000)
    assert field.evaluate().potential[0] > 0.0
    with pytest.raises(MemoryError, match="Combined"):
        field.evaluate(quantities="tidal")
    assert field.backend.mesh._tides is None


def test_refinement_weight_validation_and_particle_partition():
    rng = np.random.default_rng(121)
    x = rng.random((390, 3))
    m = rng.random(len(x))
    q = rng.random((3, 3))
    w = np.resize([0.0, 1.0, 1.0, 0.3], len(x))
    target = np.array([0.0, 0.55, 1.0])
    with pytest.raises(ValueError, match="weight"):
        _native.GravityCells(x, m, None, None, 1.0, 8.0, 0.4, w - 1.0)
    plain = _native.GravityCells(x, m, None, None, 1.0, 8.0, 0.4)
    split = _native.GravityCells(x, m, None, None, 1.0, 8.0, 0.4, w)
    args = (q, None, None, 1, True)
    with pytest.raises(ValueError, match="weights"):
        split.evaluate(*args)
    with pytest.raises(ValueError, match="weight"):
        split.evaluate(*args, -target)
    full = plain.evaluate(*args)
    left = split.evaluate(*args, target)
    right = _native.GravityCells(x, m * w, None, None, 1.0, 8.0, 0.4).evaluate(*args)
    for k, (a, b, c) in enumerate(zip(full, left, right, strict=True)):
        np.testing.assert_allclose(a, b + target.reshape((-1,) + (1,) * k) * c, rtol=1e-13, atol=2.0e-12)


@pytest.mark.parametrize("method", ["tree_ewald", "fmm_ewald", "treepm", "fmmpm", "p3m"])
@pytest.mark.parametrize("source", [-1.0e-18, 0.0, 1.0e-18])
def test_sub_ulp_separations_at_zero_survive_periodic_chart_reduction(method, source):
    # The spacing around 1.0 is much larger than this physical separation.
    # The second source pins the largest representable coordinate below L.
    g = Gravity([[source, 0.0, 0.0], [np.nextafter(1.0, 0.0), 0.4, 0.3]], [1.0, 0.02])
    q = np.zeros((4, 3))
    q[:, 0] = [-4.0e-18, -2.0e-18, 2.0e-18, 4.0e-18]
    options = {}
    if method == "p3m":
        options["refinement"] = MeshRefinement([0.0, 0.0, 0.0], 0.25, 32)
    if "ewald" not in method:
        options["mesh"] = 32
    a = g.solve(q, method=method, box_size=1.0, threads=1, **options)
    d = source - q[:, 0]
    np.testing.assert_allclose(a.acceleration[:, 0], d / np.abs(d) ** 3, rtol=3.0e-14)
    np.testing.assert_allclose(a.potential, -1.0 / np.abs(d), rtol=3.0e-14)


@pytest.mark.parametrize("x,q,box,centre", [(0.0, 1.0, 0.1, 0.0), (0.55, -0.45, 1.0, 0.55)])
def test_fine_pairs_keep_parent_separations_when_the_local_mesh_rounds_them(x, q, box, centre):
    from math import remainder

    dx = remainder(q, box) - remainder(x, box)
    assert dx != 0.0
    g = Gravity([[x, 0, 0]], [1.0])
    patch = MeshRefinement([centre, 0, 0], 0.25 * box, mesh=32)
    result = g.solve([[q, 0, 0]], method="p3m", mesh=32, box_size=box, refinement=patch)
    np.testing.assert_allclose(result.acceleration[0, 0], -dx / abs(dx) ** 3, rtol=3e-14)
    np.testing.assert_allclose(result.potential[0], -1.0 / abs(dx), rtol=3e-14)
