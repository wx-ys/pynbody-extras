"""Analytic tensor identities, frames and principal directions without a gravity backend."""

import numpy as np
import pytest
from pynbody.array import SimArray

from pynbodyext.kernels.virial import moment
from pynbodyext.properties import VirialResult, tensor_virial

ENERGY = "Msol km^2 s^-2"
RNG = np.random.default_rng(61)
X = RNG.normal(size=(13, 3))
V = RNG.normal(size=(13, 3))
M = RNG.uniform(1, 3, len(X))
T = np.array([[2.0, 1, 0], [1, -1, 0.2], [0, 0.2, -1]])


def sym(x, y):
    return (np.outer(x, y) + np.outer(y, x)) / 2


@pytest.mark.parametrize("n,signed", [(70_003, False), (3 * 32768 + 17, True)])
def test_blocked_moment_preserves_signed_off_diagonal_terms(n, signed):
    data = np.random.default_rng(45).normal(size=(n, 8))
    x, v = data[:, ::3], data[:, 1::3]
    # Advection has signed face weights. For masses, give a single particle
    # in the partial final block enough weight to detect any lost tail.
    weights = data[:, 2] * 1e4 if signed else np.abs(data[:, 2])
    if not signed:
        weights[-1] += n
    expected = np.einsum("ni,nj,n->ij", x, v, weights)
    np.testing.assert_allclose(moment(x, v, weights), (expected + expected.T) / 2, rtol=1e-12, atol=1e-7)


def test_mass_moments_by_particle_and_by_source():
    a, b = X @ T, -X * np.linalg.norm(X, axis=1)[:, None]
    r = tensor_virial(X, V, M, {"tide": a, "halo": b}, independent_sources=True)
    assert isinstance(r, VirialResult)
    assert r.sources == ("tide", "halo")
    np.testing.assert_allclose(r.center, np.average(X, axis=0, weights=M))
    np.testing.assert_allclose(r.frame_velocity, np.average(V, axis=0, weights=M))
    x, v = X - np.asarray(r.center), V - np.asarray(r.frame_velocity)
    expected = sum(m * np.outer(p, p) for p, m in zip(x, M, strict=True))
    np.testing.assert_allclose(r.I.in_units("Msol kpc^2"), expected)
    np.testing.assert_allclose(
        r.I_dot.in_units("Msol kpc km s^-1"), sum(2 * m * sym(p, q) for p, q, m in zip(x, v, M, strict=True))
    )
    np.testing.assert_allclose(r.K.in_units(ENERGY), sum(m * sym(q, q) for q, m in zip(v, M, strict=True)) / 2)
    w = np.array([sum(m * sym(p, f) for p, f, m in zip(x, field, M, strict=True)) for field in (a, b)])
    np.testing.assert_allclose(r.W.in_units(ENERGY), w)
    np.testing.assert_allclose(r.W[0], (expected @ T + T @ expected) / 2)
    np.testing.assert_allclose(r.W_total, w.sum(axis=0))
    np.testing.assert_allclose(r.residual, 2 * np.asarray(r.K) + w.sum(axis=0))
    scale = 2 * np.linalg.norm(np.asarray(r.K)) + sum(np.linalg.norm(t) for t in w)
    assert r.relative_residual == pytest.approx(np.linalg.norm(np.asarray(r.residual)) / scale)
    np.testing.assert_allclose(r.traces.W, np.trace(w, axis1=-2, axis2=-1))
    eig = r.principal.W
    assert eig.resolved.all()
    for j in range(2):
        axes = eig.directions[j]
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(axes @ np.diag(eig.eigenvalues[j]) @ axes.T, w[j], atol=1e-13)


def test_uniform_field_is_not_internal_tide_even_at_large_offsets():
    field = np.broadcast_to([1.23e15, -1.14e16, 1e13], X.shape)
    result = tensor_virial(X + 1e8, V + 1e6, M, field)
    reference = tensor_virial(X, V, M, np.zeros_like(X))
    np.testing.assert_array_equal(result.W, 0.0)
    np.testing.assert_array_equal(result.frame_acceleration, field[0])
    np.testing.assert_allclose(result.I, reference.I, atol=5e-7)
    np.testing.assert_allclose(result.K, reference.K, atol=5e-9)
    point = tensor_virial([[2, 3, 0]], [[1, 8, 0]], [9], [[0, 1, 2]])
    assert np.isnan(point.relative_residual)
    assert not point.principal.I.resolved.any()


def test_translating_origin_and_inertial_force_differ():
    g = np.array([2.0, 3.0, -1.0])
    inertial = tensor_virial(X, V, M, X * 0 + g, frame="inertial", center=[1, 0, 0])
    moving = tensor_virial(X, V, M, X * 0 + g, frame="translating", center=[1, 0, 0], frame_acceleration=g)
    np.testing.assert_allclose(inertial.W_total, sym(M @ (X - [1, 0, 0]), g))
    np.testing.assert_allclose(moving.frame_terms["translation"], -inertial.W_total)
    np.testing.assert_allclose(moving.residual, 2 * np.asarray(moving.K))


def test_rotating_bar_tensor_and_true_velocities():
    pos = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    vel = np.cross([0, 0, 2], pos)
    a = -4 * pos
    result = tensor_virial(pos, vel, [1, 1], a)
    np.testing.assert_allclose(result.residual, np.diag([-8, 8, 0]))
    assert result.traces.residual == 0 and result.relative_residual > 0.5
    spin = tensor_virial(pos, vel, [1, 1], a, frame="rotating", omega=[0, 0, 2])
    np.testing.assert_array_equal(spin.K, 0)
    np.testing.assert_array_equal(spin.residual, 0)
    assert spin.frame_terms["centrifugal"][0, 0] == 8
    assert spin.velocity_convention == "rotating"


def test_rotating_frame_with_euler_and_coriolis_terms():
    w, dw = np.array([1, -1, 2]), np.array([4, -3, 1])
    u = V - np.cross(w, X)
    a = 2 * np.cross(w, u) + np.cross(dw, X) + np.cross(w, np.cross(w, X))
    result = tensor_virial(X, V, M, a, frame="rotating", omega=w, omega_dot=dw)
    expected = sum(m * np.outer(v, v) for m, v in zip(M, u, strict=True))
    np.testing.assert_allclose(result.residual, expected, atol=1e-13)
    np.testing.assert_allclose(2 * np.asarray(result.K), expected)


def test_physical_unit_conversions_and_rotation_covariance():
    q = np.linalg.qr(RNG.normal(size=(3, 3)))[0]
    r = tensor_virial(X, V, M, X @ T)
    other = tensor_virial(
        SimArray(1e3 * X @ q.T, "pc"),
        SimArray(1e3 * V @ q.T, "m s^-1"),
        SimArray(M / 1e4, "1e4 Msol"),
        SimArray(X @ T @ q.T / 1e3, "km^2 s^-2 pc^-1"),
    )
    for key in ("I", "K", "I_dot", "W", "residual"):
        np.testing.assert_allclose(other[key], q @ np.asarray(r[key]) @ q.T, atol=1e-12)
    assert other.relative_residual == pytest.approx(r.relative_residual)


@pytest.mark.parametrize(
    "options",
    [
        {"frame": "corotating"},
        {"frame": "translating"},
        {"omega": [0, 0, 1]},
        {"frame": "rotating"},
        {"frame": "inertial", "frame_acceleration": [1, 0, 0]},
        {"frame_velocity": [2, 0, 0]},
        {"center": [0]},
        {"ids": [3] * 13},
    ],
)
def test_bad_observer_or_identity(options):
    with pytest.raises(ValueError):
        tensor_virial(X, V, M, X, **options)


@pytest.mark.parametrize("scale", [1.0e-180, 1.0e180])
def test_dimensionless_balance_is_independent_of_mass_scale(scale):
    x = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
    v = np.array([[0.0, 1.0, 0], [0.0, -1.0, 0]])
    result = tensor_virial(x, v, np.full(2, scale), -x, axis=[3.0, 0, 0])
    assert result.relative_residual == pytest.approx(1 / np.sqrt(2))
    assert float(result.scale) / scale == pytest.approx(4)
    assert float(result.projected.W_total) / scale == pytest.approx(-2)
    assert result.coordinates == "physical xyz" and result.input_velocity == "physical"


def test_invalid_physics_and_unknown_acceleration():
    with pytest.raises(ValueError, match="double count"):
        tensor_virial(X, V, M, {"first": X, "alias": X}, independent_sources=True)
    with pytest.raises(ValueError, match="velocity"):
        tensor_virial(X, None, M, X)
    for mass, field in [(M * 0, X), (-M, X), (M, X[:-1]), (M, X * np.nan), (M, {}), (M, {"a": X, "b": -X})]:
        with pytest.raises(ValueError):
            tensor_virial(X, V, mass, field)
    with pytest.raises(ValueError):
        tensor_virial(np.empty((0, 3)), np.empty((0, 3)), [], np.empty((0, 3)))
