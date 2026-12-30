"""Continuum and discrete field checks, with separate error budgets."""

import numpy as np
import pytest
from native_helpers import require_native

require_native()

from pynbodyext.gravity import Gravity, KernelKind


def _shell_data(plummer, shells, angular):
    # u = M(<r)^(1/3), with the total mass, radius or Plummer
    # length set to one. Midpoint quadrature with exact shell masses.
    edges = np.linspace(0, 1, shells + 1)
    u = 0.5 * (edges[:-1] + edges[1:])
    r = u / np.sqrt(1 - u * u) if plummer else u
    weights = np.diff(edges**3)
    mu, w = np.polynomial.legendre.leggauss(angular)
    phi = np.pi * np.arange(8) / 4.0
    s = np.sqrt(1 - mu**2)[:, None]
    dirs = np.stack(np.broadcast_arrays(s * np.cos(phi), s * np.sin(phi), mu[:, None]), axis=-1)
    xyz = (r[:, None, None, None] * dirs).reshape(-1, 3)
    m = np.broadcast_to(weights[:, None, None] * w[None, :, None] / 16, (shells, angular, 8)).reshape(-1)
    p = np.array([0.0, 0.25, 0.5, 0.75, 0.875])
    radii = p / np.sqrt(1 - p * p) if plummer else np.r_[p, 1, 1.5, 2.5]
    if plummer:
        exact = -1 / np.sqrt(1 + radii**2)
        force = radii * exact**3
    else:
        exact = -0.5 * (3 - radii * radii)
        exact[radii > 1] = -1 / radii[radii > 1]
        force = -radii / np.maximum(radii, 1) ** 3
    # Tilt polar probes away from the tree axes.
    axes = np.array([[1, 2, 2], [2, 1, -2], [2, -2, 1]]) / 3
    return xyz @ axes, m, radii[:, None] * axes[2], exact, force[:, None] * axes[2]


@pytest.mark.parametrize("plummer", [False, True])
def test_spherical_models_converge_and_solver_errors_are_distinct(plummer):
    # The Plummer sphere is a mass distribution of unsoftened particles.
    # Here the analytic scale length is unrelated to pair softening.
    errors = []
    for radial, angular in [(8, 32), (16, 160)]:
        xyz, m, q, phi, force = _shell_data(plummer, radial, angular)
        np.testing.assert_allclose(m.sum(), 1.0, atol=2e-15, rtol=0)
        g = Gravity(xyz, m)
        direct = g.solve(q, method="direct", threads=1)
        errors.append(
            [np.max(np.abs(direct.potential - phi)), np.max(np.linalg.norm(direct.acceleration - force, axis=1))]
        )
        assert np.linalg.norm(direct.acceleration[0]) < 5e-14
    np.testing.assert_array_less(errors[1], np.array(errors[0]) * 0.4)
    np.testing.assert_array_less(errors[1], [0.01, 3.0e-5])
    for method in ("tree", "fmm"):
        r = g.solve(q, method=method, multipole_order=5, theta=0.24, threads=2)
        np.testing.assert_allclose(r.potential, direct.potential, rtol=0, atol=5e-6)
        np.testing.assert_allclose(r.acceleration, direct.acceleration, rtol=0, atol=2e-5)


@pytest.mark.parametrize("law", [KernelKind.Plummer, KernelKind.Spline])
def test_zoom_like_distribution_mixed_lengths_and_high_mass_contrast(law):
    rng = np.random.default_rng(84214)
    n = 1300
    x = rng.uniform(-1, 1, (n, 3))
    x[:1000] *= 0.002
    mass = np.r_[np.full(1000, 1e-7), rng.lognormal(0, 1.5, n - 1000)]
    mass /= mass.sum()
    h = np.where(np.arange(n) < 1000, 1e-4, 0.02)
    g = Gravity(x, mass, h, law)
    rows = np.r_[np.arange(64), np.arange(n - 32, n), np.full(32, -1)]
    q = np.vstack([x[rows[:96]], rng.normal(0, 0.01, (32, 3))])
    lengths = np.where(rows >= 0, h[rows], 0.0)
    extra = {"source_indices": rows, "target_softening": lengths}
    ref = g.solve(q, method="direct", **extra)
    bounded = g.prepare(
        "fmm", theta=0.7, multipole_order=4, rtol=1e-3, atol=1e-8, error_policy="bounded", block_size=47, threads=3
    )
    actual = bounded.evaluate(q, **extra)
    err = np.linalg.norm(actual.acceleration - ref.acceleration, axis=1)
    assert np.all(err <= 1e-8 + 1e-3 * np.linalg.norm(ref.acceleration, axis=1))
    assert err.max() <= actual.diagnostics["max_acceleration_bound"] + 1.0e-11
    order = rng.permutation(len(rows))
    repeat = bounded.evaluate(q[order], source_indices=rows[order], target_softening=lengths[order])
    delta = np.linalg.norm(repeat.acceleration - ref.acceleration[order], axis=1)
    assert np.all(delta <= 1e-8 + 1e-3 * np.linalg.norm(ref.acceleration[order], axis=1))
