"""Conservation, discrete symbols, self forces and free-space mesh limits."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind
from pynbodyext.kernels.grids import _stencil

ALL = ("potential", "acceleration", "tidal")
ASSIGNMENT = ("ngp", "cic", "tsc", "pcs")


@pytest.mark.parametrize("order", range(1, 5))
def test_scatter_gather_is_adjoint_and_mass_conserving(order):
    rng = np.random.default_rng(1100)
    points = rng.uniform(-11, 13, (1000, 3))
    points[:4, 0] = [0, 0.5, 8.5, -0.5]
    m = rng.random(len(points))
    grid = np.zeros((9,) * 3)
    _native.gravity_deposit(points, m, grid, order)
    assert np.min(grid) >= 0
    np.testing.assert_allclose(grid.sum(), m.sum(), rtol=3e-15)
    data = rng.normal(size=(2, *grid.shape))
    result = _native.gravity_sample(points, data, order, False, 2)
    np.testing.assert_allclose(m @ result, np.sum(grid * data, axis=(1, 2, 3)), rtol=3e-14, atol=2e-13)
    if order <= 2:
        ref = np.zeros_like(grid)
        edges = (np.arange(10) - 0.5,) * 3
        for row, cell, w in _stencil((points + 0.5) % 9 - 0.5, edges, ASSIGNMENT[order - 1], True):
            np.add.at(ref.ravel(), cell, m[row] * w)
        np.testing.assert_allclose(grid, ref, atol=1e-14)


@pytest.mark.parametrize("n", [11, 12])
@pytest.mark.parametrize("poisson,gradient", [("spectral", "spectral"), ("discrete", "centered")])
def test_single_mode_amplitude_sign_normalization_and_tides(n, poisson, gradient):
    box = 2.7
    dx = box / n
    x = np.indices((n,) * 3).reshape(3, -1).T * dx
    k = 4 * np.pi / box
    delta = 0.7
    rho = 2 + delta * np.cos(k * x[:, 0])
    g = Gravity(x, rho * dx**3)
    result = g.solve(
        x, method="pm", box_size=box, mesh=n, assignment="ngp", poisson=poisson, gradient=gradient, quantities=ALL
    )
    q = k if poisson == "spectral" else 2 * np.sin(k * dx / 2) / dx
    d = k if gradient == "spectral" else np.sin(k * dx) / dx
    amplitude = -4 * np.pi * delta / q**2
    np.testing.assert_allclose(result.potential, amplitude * np.cos(k * x[:, 0]), atol=8e-15)
    np.testing.assert_allclose(result.acceleration[:, 0], amplitude * d * np.sin(k * x[:, 0]), atol=2e-14)
    np.testing.assert_allclose(result.acceleration[:, 1:], 0, atol=1e-14)
    np.testing.assert_allclose(result.tidal[:, 0, 0], -4 * np.pi * delta * np.cos(k * x[:, 0]), atol=3e-14)
    np.testing.assert_allclose(result.tidal[:, 1:, :], 0, atol=3e-14)


def test_nyquist_odd_derivatives_vanish_but_curvature_survives():
    n = 8
    x = np.indices((n,) * 3).reshape(3, -1).T
    y = (-1.0) ** (x[:, 0] + x[:, 2])
    g = Gravity(x, 2 + y)
    result = g.solve(x, method="pm", mesh=n, box_size=n, assignment="ngp", quantities=ALL)
    np.testing.assert_allclose(result.acceleration, 0, atol=2e-14)
    np.testing.assert_allclose(result.tidal[:, 0, 2], 0, atol=2e-14)
    np.testing.assert_allclose(result.tidal[:, 0, 0], -2 * np.pi * y, atol=2e-14)


@pytest.mark.parametrize("assignment", ASSIGNMENT)
@pytest.mark.parametrize("interlace", [False, True])
def test_mesh_self_removal_uses_actual_subcell_phase(assignment, interlace):
    p = np.array([[0.283, 0.931, 0.501]])
    field = Gravity(p, [3.0]).prepare(
        "pm", box_size=1, mesh=15, assignment=assignment, interlace=interlace, compensate=True
    )
    result = field.evaluate(quantities=ALL)
    np.testing.assert_allclose(result.potential, 3 * 2.837297479480619, atol=1e-11, rtol=0.0)
    np.testing.assert_allclose(result.acceleration, 0, atol=1e-10)
    np.testing.assert_allclose(result.tidal[0], 4 * np.pi * np.eye(3), atol=2e-8, rtol=0.0)
    np.testing.assert_allclose(field.evaluate(p, source_indices=[0]).potential, result.potential)
    assert field.evaluate(p).potential[0] < 0


def test_periodic_mesh_reuse_linear_components_momentum_and_chunking(monkeypatch):
    rng = np.random.default_rng(520)
    x = rng.random((240, 3))
    m = rng.uniform(0.2, 1, len(x))
    p = rng.random((33, 3))
    opts = {"method": "pm", "mesh": 18, "assignment": "tsc", "interlace": True, "box_size": 1}
    g = Gravity(x, m)
    field = g.prepare(**opts, block_size=9)
    parts = [Gravity(x[c::2], m[c::2]).prepare(**opts) for c in range(2)]
    np.testing.assert_allclose(m @ field.evaluate().acceleration, 0, atol=3e-11)
    combined = field.evaluate(p, quantities=ALL)
    for key in ALL:
        total = sum(getattr(f.evaluate(p, quantities=ALL), key) for f in parts)
        np.testing.assert_allclose(getattr(combined, key), total, rtol=2e-12, atol=3e-11)
    # Neither scatter nor an FFT may repeat after a field has been built.
    from pynbodyext.gravity import _mesh

    def rebuilt(*args, **kwargs):
        pytest.fail("mesh rebuilt on warm query")

    monkeypatch.setattr(_mesh.fft, "rfftn", rebuilt)
    monkeypatch.setattr(_native, "gravity_deposit", rebuilt)
    np.testing.assert_allclose(
        field.evaluate(p + [1, -2, 0], quantities=ALL).acceleration, combined.acceleration, atol=2e-11
    )


def test_isolated_padded_mesh_does_not_wrap_opposite_faces():
    x = np.array([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    mass = [1.0, 2.0, 3.0]
    g = Gravity(x, mass)
    isolated = g.prepare("pm", boundary="isolated", mesh=12, box_size=2, origin=[-1, -1, -1], assignment="cic")
    direct = g.solve(method="direct", quantities=ALL)
    result = isolated.evaluate(quantities=ALL)
    for name in ALL:
        np.testing.assert_allclose(getattr(result, name), getattr(direct, name), rtol=2e-11, atol=3e-11)
    with pytest.raises(ValueError, match="inside"):
        isolated.evaluate([[1.001, 0, 0]])


def test_mesh_configuration_and_memory_checks_precede_allocations():
    g = Gravity([[0.0, 0.0, 0.0]], [1.0])
    with pytest.raises(MemoryError, match="max_mesh_bytes"):
        g.prepare("pm", mesh=1024, box_size=1, max_mesh_bytes=2**25)
    for kwargs in (
        {"mesh": True},
        {"mesh": 1},
        {"assignment": "sph"},
        {"gradient": "bad"},
        {"poisson": "bad"},
        {"interlace": "yes"},
        {"fft_workers": 0},
    ):
        with pytest.raises(ValueError):
            g.prepare("pm", box_size=1, **kwargs)
    with pytest.raises(ValueError, match="softening"):
        Gravity(g.pos, g.mass, 0.01, KernelKind.Spline).prepare("pm", box_size=1)


def test_resolved_mode_gradient_converges_through_cic_sampling():
    errors = []
    for n in (12, 24, 48):
        x = np.indices((n,) * 3).reshape(3, -1).T / n
        m = (2 + np.cos(2 * np.pi * x[:, 0])) / n**3
        field = Gravity(x, m).prepare("pm", mesh=n, box_size=1, assignment="cic")
        target = np.array([[0.25 + 0.5 / n, 0.5, 0.5]])
        step = np.array([1.0e-6, 0, 0])
        derivative = (field.evaluate(target - step).potential - field.evaluate(target + step).potential) / 2.0e-6
        errors.append(abs(float(derivative[0] - field.evaluate(target).acceleration[0, 0])))
    assert errors[1] < 0.3 * errors[0] and errors[2] < 0.3 * errors[1]


def test_staggered_tsc_suppresses_grid_phase_variation_for_a_long_mode():
    n = 12
    ix = np.indices((n,) * 3).reshape(3, -1).T
    target = np.array([[0.13, 0.25, 0.2]])
    samples = []
    for shift in np.linspace(0, 1, 12, endpoint=False):
        x = (ix + shift) / n
        m = (2 + np.cos(2 * np.pi * x[:, 0])) / n**3
        g = Gravity(x, m)
        samples.append(
            [
                g.solve(
                    target, method="pm", mesh=n, box_size=1, assignment="tsc", compensate=True, interlace=flag
                ).acceleration[0, 0]
                for flag in (False, True)
            ]
        )
    scatter = np.std(samples, axis=0)
    assert scatter[1] < 0.3 * scatter[0]


def test_mesh_rejects_unsafe_native_buffers():
    data = np.zeros((4, 4, 4))
    with pytest.raises((ValueError, TypeError)):
        _native.gravity_deposit(np.zeros((1, 3)), np.ones(1), data.astype(np.float32), 2)
    with pytest.raises(ValueError, match="share"):
        _native.gravity_deposit(data.ravel()[:3].reshape(1, 3), np.ones(1), data, 2)
    with pytest.raises(ValueError, match="finite"):
        _native.gravity_sample(np.full((2, 3), np.nan), data[None], 2, False, 1)


@pytest.mark.parametrize("method", ["pm", "p3m", "treepm", "fmmpm"])
def test_periodic_mesh_preserves_phase_when_only_the_origin_is_far_away(method):
    # Each shift is an exact integer number of periods. Subtracting it
    # first would round different particle phases to the same grid node.
    rng = np.random.default_rng(4274)
    x = rng.integers(0, 128, (23, 3)) / 128
    q = rng.integers(0, 128, (7, 3)) / 128
    g = Gravity(x, rng.lognormal(size=len(x)))
    options = {"box_size": 1.0, "mesh": 32, "assignment": "pcs", "interlace": True, "threads": 1}
    ref = g.prepare(method, origin=[0, 0, 0], **options)
    shifted = g.prepare(method, origin=[2.0**53, -(2.0**52), 2.0**54], **options)
    for points in (None, q):
        a = ref.evaluate(points, quantities=ALL)
        b = shifted.evaluate(points, quantities=ALL)
        for name in ALL:
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_grid_keeps_its_offset_when_only_the_particles_and_probes_are_distant():
    x = np.array([[0.25, 0.5, 0.75], [0.75, 0.5, 0.0]])
    q = np.array([[0.5, 0.25, 0.0]])
    origin = np.array([0.09, 0.071, 0.02])

    def query(offset):
        field = Gravity(x + offset, [1.0, 2.0]).prepare("pm", mesh=20, box_size=1.0, origin=origin, threads=1)
        return field.evaluate(q + offset, quantities=ALL)

    ref = query(0.0)
    shifted = query(2.0**50)
    for name in ALL:
        np.testing.assert_array_equal(getattr(ref, name), getattr(shifted, name))


@pytest.mark.parametrize("gradient", ["spectral", "potential"])
def test_mesh_gather_batches_preserve_full_fmm_receivers_and_matched_diagonals(monkeypatch, gradient):
    from pynbodyext.gravity import _mesh

    rng = np.random.default_rng(3205)
    g = Gravity(rng.random((1031, 3)), rng.lognormal(size=1031))
    field = g.prepare(
        "fmmpm",
        box_size=1,
        origin=[0.9, -0.05, 0.12],
        mesh=32,
        gradient=gradient,
        assignment="pcs",
        interlace=True,
        threads=2,
        leaf_capacity=4,
    )
    rows = np.r_[np.arange(44), -np.ones(7, dtype=np.int64)]
    q = np.vstack([g.pos[:44], rng.random((7, 3))])

    def query():
        return field.evaluate(quantities=ALL), field.evaluate(q, source_indices=rows, quantities=ALL)

    before = query()
    sizes = []
    chunks = _mesh.grid_slices
    gather = _native.gravity_sample

    def observed(x, *args):
        sizes.append(len(x))
        return gather(x, *args)

    monkeypatch.setattr(_mesh, "grid_slices", lambda n: chunks(n, batch=29))
    monkeypatch.setattr(_native, "gravity_sample", observed)
    after = query()
    assert max(sizes) == 29
    assert after[0].diagnostics["symmetric_walk"]
    for expected, actual in zip(before, after, strict=True):
        assert actual.diagnostics == expected.diagnostics
        for name in ALL:
            np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))
