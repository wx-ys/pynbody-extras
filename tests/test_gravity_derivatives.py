"""Spatial derivatives of one fixed mesh potential and the corresponding self term."""

import numpy as np
import pytest
from native_helpers import require_native
from scipy.ndimage import map_coordinates

require_native()

from pynbodyext import _native
from pynbodyext.gravity import Gravity, KernelKind, MeshRefinement

ALL = ("potential", "acceleration", "tidal")


def _differentiate(evaluate, x, step):
    """Take the negative potential derivative and the acceleration Jacobian."""
    force = np.empty_like(x)
    tensor = np.empty((len(x), 3, 3))
    for axis, delta in enumerate(step * np.eye(3)):
        a, b = evaluate(x + delta), evaluate(x - delta)
        force[:, axis] = (b.potential - a.potential) / (2 * step)
        tensor[:, :, axis] = (a.acceleration - b.acceleration) / (2 * step)
    return force, tensor


def test_pcs_derivatives_reproduce_external_cardinal_interpolation():
    rng = np.random.default_rng(17)
    grid = rng.normal(size=(1, 13, 13, 13))
    points = rng.uniform(-39, 39, (200, 3))

    def scalar(x):
        return map_coordinates(grid[0], x.T, order=3, prefilter=False, mode="grid-wrap")

    first = _native.gravity_sample(points, grid, 4, False, 2, 1)
    full = _native.gravity_sample(points, grid, 4, False, 2, 2)
    np.testing.assert_allclose(first, full[:, :4], atol=2e-14)
    np.testing.assert_allclose(full[:, 0], scalar(points), atol=4e-14)
    step = 7e-5
    for i, dx in enumerate(np.eye(3) * step):
        np.testing.assert_allclose(full[:, 1 + i], (scalar(points + dx) - scalar(points - dx)) / (2 * step), atol=3e-8)
    for k, (i, j) in enumerate(zip(*np.triu_indices(3), strict=True)):
        dx, dy = step * np.eye(3)[[i, j]]
        estimate = (
            scalar(points + dx + dy) - scalar(points + dx - dy) - scalar(points - dx + dy) + scalar(points - dx - dy)
        ) / (4 * step**2)
        np.testing.assert_allclose(full[:, 4 + k], estimate, atol=7e-7)
    # A constant potential offset must not make artificial force or tides.
    zero = _native.gravity_sample(points, np.full_like(grid, 1e18), 4, False, 1, 2)
    np.testing.assert_array_equal(zero[:, 1:], 0.0)


@pytest.mark.parametrize("method", ["isolated", "pm", "p3m", "treepm", "fmmpm"])
def test_interpolated_potential_gradient_in_physical_lengths(method):
    rng = np.random.default_rng(122)
    box = 2.3
    offset = np.array([0.7, -0.1, 0.18])
    x = offset + box * rng.random((75, 3))
    q = offset + box * rng.uniform(0.05, 0.95, (34, 3))
    m = rng.uniform(0.005, 0.01, len(x))
    pure = method in ("isolated", "pm")
    g = Gravity(x, m) if pure else Gravity(x, m, 0.028, KernelKind.Plummer)
    options = {
        "method": "pm" if method == "isolated" else method,
        "origin": offset,
        "box_size": box,
        "mesh": 32,
        "assignment": "pcs",
        "threads": 2,
        "block_size": 11,
    }
    if method == "isolated":
        options.update(boundary="isolated")
    else:
        options.update(interlace=True)
    if method in ("treepm", "fmmpm"):
        options.update(theta=0)
    field = g.prepare(gradient="potential", **options)
    result = field.evaluate(q, quantities=ALL)
    direct = g.solve(q, **options)
    np.testing.assert_allclose(result.potential, direct.potential, atol=2e-13, rtol=2e-13)
    force, tensor = _differentiate(field.evaluate, q, 2e-6 * box)
    np.testing.assert_allclose(result.acceleration, force, atol=4e-8, rtol=2e-7)
    np.testing.assert_allclose(result.tidal, tensor, atol=4e-7, rtol=6e-7)
    np.testing.assert_allclose(result.tidal, result.tidal.swapaxes(1, 2), atol=0)
    assert result.diagnostics["gradient"] == "potential"
    assert result.diagnostics["mesh_peak_estimate"] < direct.diagnostics["mesh_peak_estimate"]
    assert field.backend is not None
    mesh = field.backend if pure else field.backend.mesh
    assert mesh._tides is None
    assert all(arr.shape[0] == 1 for arr in mesh.fields)


@pytest.mark.parametrize("method", ["isolated", "pm", "p3m"])
def test_matched_derivatives_remove_only_the_central_particle(method):
    rng = np.random.default_rng(1683)
    box = 1.11
    x = box * rng.random((17, 3))
    x[:2] = [[0.1, 0.0, 0.6], [box, 0.5, 0.2]]
    m = rng.uniform(0.1, 2, len(x))
    options = {
        "method": "pm" if method == "isolated" else method,
        "box_size": box,
        "mesh": 32,
        "threads": 1,
        "assignment": "pcs",
        "gradient": "potential",
    }
    if method == "isolated":
        options.update(boundary="isolated")
    else:
        options.update(interlace=True)
    g = Gravity(x, m)
    result = g.solve(quantities=ALL, **options)
    rows = np.array([13, 0, 1, 13])
    subset = g.solve(x[rows], source_indices=rows, quantities=ALL, **options)
    for name in ALL:
        np.testing.assert_allclose(getattr(subset, name), getattr(result, name)[rows], atol=2.0e-11)
    for i in rows[:3]:
        weights = m.copy()
        weights[i] = 0
        other = Gravity(x, weights).solve(x[i : i + 1], quantities=ALL, **options)
        regular_phi = regular_tidal = 0.0
        if method != "isolated":
            regular_phi = m[i] * 2.837297479480619 / box
            regular_tidal = m[i] * 4 * np.pi / (3 * box**3)
        np.testing.assert_allclose(result.potential[i], other.potential[0] + regular_phi, atol=1e-11)
        np.testing.assert_allclose(result.acceleration[i], other.acceleration[0], atol=5e-11)
        np.testing.assert_allclose(result.tidal[i], other.tidal[0] + regular_tidal * np.eye(3), atol=1.0e-9)


def test_derivative_mesh_has_explicit_stencil_and_memory_contracts():
    g = Gravity([[0.5, 0.5, 0.5]], [1.0])
    options = {"method": "pm", "mesh": 32, "box_size": 1, "gradient": "potential"}
    for a in ("ngp", "cic", "tsc"):
        with pytest.raises(ValueError, match="pcs"):
            g.prepare(assignment=a, **options)
    fields = np.ones((1, 4, 4, 4))
    for data, order, degree in ((fields, 3, 1), (fields, 4, -1), (fields, 4, 3), (fields.repeat(2, axis=0), 4, 2)):
        with pytest.raises(ValueError):
            _native.gravity_sample(g.pos, data, order, False, 1, degree)
    with pytest.raises(ValueError, match="refinement"):
        g.prepare(
            "p3m",
            mesh=32,
            box_size=1,
            gradient="potential",
            assignment="pcs",
            refinement=MeshRefinement([0.5, 0.5, 0.5], 0.2, 40),
        )
    cap = 32**3 * 8 * 9
    g.solve(assignment="pcs", quantities=ALL, max_mesh_bytes=cap, **options)
    with pytest.raises(MemoryError):
        g.prepare(assignment="pcs", max_mesh_bytes=cap - 1, **options)


def test_interlaced_angular_errors_from_the_split_to_the_cutoff():
    # A cubic lattice has a real anisotropy. Subtract the periodic reference
    # on each ray before measuring the grid error at fixed separation.
    rng = np.random.default_rng(996)
    n = 48
    rays = np.vstack((np.eye(3), [1, 1, 0], [1, 1, 1], rng.normal(size=(62, 3))))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    radii = np.array([0.4, 1, 2.2, 3.5, 5, 7, 9.8, 10.5, 10.6, 10.7, 11.1])
    shifts = 1.25 / n * (radii[:, None, None] * rays).reshape(-1, 3)
    source = np.array([0.9811, 0.2732, 0.317])
    g = Gravity([source], [1.0])
    q = source + shifts
    ref = g.solve(q, method="ewald", box_size=1, tolerance=1e-14, threads=1)
    amplitude = np.linalg.norm(ref.acceleration, axis=1)
    unit = np.tile(rays, (len(radii), 1))
    for gradient, limit, residual in (("spectral", 3e-5, 3e-4), ("potential", 2.5e-4, 1e-8)):
        scatter = []
        for stagger in (False, True):
            f = g.prepare("p3m", mesh=n, box_size=1, threads=1, assignment="pcs", interlace=stagger, gradient=gradient)
            field = f.evaluate(q)
            delta = (field.acceleration - ref.acceleration) / amplitude[:, None]
            radial = (delta * unit).sum(axis=1)
            scatter.append(np.max(np.ptp(radial.reshape((len(radii), -1)), axis=1)))
        assert scatter[1] < 0.15 * scatter[0]
        assert np.linalg.norm(delta, axis=1).max() < limit
        assert np.max(np.abs((field.potential - ref.potential) / ref.potential)) < 2e-5
        derivative, _ = _differentiate(f.evaluate, q, 1e-7)
        error = np.linalg.norm(field.acceleration - derivative, axis=1) / amplitude
        assert np.quantile(error, 0.99) < residual
        assert field.diagnostics["mesh_force_antisymmetric"] == (gradient == "spectral")


def test_fixed_pcs_orbit_converges_under_timestep_refinement():
    from pynbodyext.properties import integrate_orbit, particle_field

    origin = np.array([0.135, 0.067, 0.224])
    field = particle_field(
        [origin],
        [1e10],
        method="p3m",
        mesh=48,
        box_size=16.0,
        softening=0.08,
        kernel="spline",
        assignment="pcs",
        gradient="potential",
        threads=1,
    )
    initial = origin + [1.4, 0.0, 0.0]
    spread = []
    # Keep the same physical time span of 48 Myr on each pass.
    for n in (40, 160):
        track = integrate_orbit(field, initial, [0, 170.0, 5.0], steps=n, dt=48.0 / n, method="yoshida4")
        energy = np.asarray(track.energy)
        spread.append(np.ptp(energy) / abs(energy.flat[0]))
    assert spread[1] < 3e-5 and spread[1] < 0.1 * spread[0]
