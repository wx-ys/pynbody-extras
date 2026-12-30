"""Projection reuse, finite-sample covariance and phase-preserving filters."""

import numpy as np
import pytest
from scipy.special import eval_gegenbauer

from pynbodyext.kernels import _scf


def sources(n=157):
    rng = np.random.default_rng(19)
    return rng.normal(size=(n, 3)), rng.uniform(0.1, 3.0, n)


@pytest.mark.parametrize("alpha", [1, 1.5, 7, 33.5])
def test_linear_recurrence_has_the_legacy_scale(alpha):
    x = np.linspace(-1, 1, 513)
    actual = _scf.radial_sequence(x, alpha, 64)
    expected = eval_gegenbauer(np.arange(65)[:, None], alpha, x)
    # Near a root use the scale of the preceding polynomial.
    scale = np.maximum.reduce([np.ones_like(actual), np.abs(expected), np.abs(np.roll(expected, 1, axis=0))])
    assert np.max(np.abs(actual - expected) / scale) < 2e-11


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
@pytest.mark.parametrize("symmetry", ["none", "axisymmetric", "axisymmetric_even", "triaxial"])
def test_reuse_matches_independent_legacy_projection_and_gradient(basis, symmetry):
    x, mass = sources(8301)
    x[0] = 0
    x[1, :2] = 0
    raw = _scf.project_statistics(x, mass, 1.7, 9, 6, basis)
    for n, degree in [(0, 0), (3, 2), (7, 5), (9, 6)]:
        fit, stats = _scf.truncate(raw, n, degree, symmetry, 0, ())
        expected = _scf.project(x, mass, 1.7, n, degree, symmetry, basis)
        np.testing.assert_allclose(fit, expected, atol=3e-10, rtol=3e-11)
        np.testing.assert_array_equal(stats["raw"], fit)
        assert np.all(stats["variance"] >= 0)
        assert not np.shares_memory(fit, raw["raw"])
        for actual, ref in zip(
            *[_scf.scf_field(c, 1.7, 1, "numpy", basis)(x[:20]) for c in (fit, expected)], strict=True
        ):
            np.testing.assert_allclose(actual, ref, rtol=2e-11, atol=1e-9)


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
@pytest.mark.parametrize("bootstrap", [0, 5])
def test_restricted_zonal_statistics_match_full_candidate_group(basis, bootstrap):
    x, mass = sources(8250)
    x[1, :2] = x[0] = 0
    args = x, mass, 1.7, 9, 7, basis
    opts = {"bootstrap": bootstrap, "seed": 33}
    raw = _scf.project_statistics(*args, **opts)
    fast = _scf.project_statistics(*args, **opts, even_zonal=True)
    for n, degree in [(0, 0), (2, 3), (5, 4), (9, 7)]:
        settings = n, degree, "axisymmetric_even", 1.5, ((3, 2, 0),)
        a, left = _scf.truncate(raw, *settings)
        b, right = _scf.truncate(fast, *settings)
        np.testing.assert_allclose(a, b, rtol=3e-12, atol=3e-12)
        for name in left:
            np.testing.assert_allclose(left[name], right[name], rtol=3e-12, atol=3e-12)


@pytest.mark.parametrize("basis", ["hernquist", "plummer"])
def test_weighted_sandwich_covariance_against_one_particle_projections(basis):
    x, mass = sources(33)
    mass[::3] *= 7
    mass[2] = 0
    raw = _scf.project_statistics(x, mass, 2, 3, 4, basis)
    contributions = np.stack(
        [_scf.project(p[None], np.array([w]), 2, 3, 4, "none", basis) for p, w in zip(x, mass, strict=True)]
    )
    influence = contributions - mass[:, None, None] * contributions.sum(axis=0) / mass.sum()
    covariance = np.einsum("pni,pnj->nij", influence, influence) * len(mass) / (len(mass) - 1)
    np.testing.assert_allclose(raw["variance"], np.diagonal(covariance, axis1=1, axis2=2), rtol=5e-12)
    for degree in range(1, 5):
        for order in range(1, degree + 1):
            k = degree**2 + 2 * order - 1
            np.testing.assert_allclose(raw["cross"][:, k], covariance[:, k, k + 1], rtol=3e-11, atol=1e-10)


def test_paired_power_shrinkage_commutes_with_rotation_and_protects_selected_modes():
    x, mass = sources()
    angle = 0.72
    u = np.cos(angle)
    v = np.sin(angle)
    rotated = x @ np.array([[u, v, 0], [-v, u, 0], [0, 0, 1]])
    fits = []
    for points in (x, rotated):
        raw = _scf.project_statistics(points, mass, 0.9, 5, 4, "plummer")
        c, stats = _scf.truncate(raw, 5, 4, "none", 3.0, (1, (0, 2, 2)))
        assert stats["gain"][0, 0] == 1
        assert np.all(stats["gain"][:, 2:4] == 1)
        assert np.all(stats["gain"][0, 7:9] == 1)
        assert np.all(stats["gain"][1:, 7:9] < 1)
        assert np.all(stats["gain"][1:, 7] == stats["gain"][1:, 8])
        np.testing.assert_allclose(c, stats["raw"] * stats["gain"])
        fits.append(c)
    for degree in range(1, 5):
        for order in range(1, degree + 1):
            k = degree**2 + 2 * order - 1
            pair = [a[:, k] + 1j * a[:, k + 1] for a in fits]
            np.testing.assert_allclose(pair[1], pair[0] * np.exp(1j * angle * order), atol=3e-12)


def test_poisson_bootstrap_reproducible_and_close_to_iid_variance():
    x, mass = sources(4000)
    args = (x, mass, 1.2, 2, 2, "plummer")
    a = _scf.project_statistics(*args)
    b, c, d = [_scf.project_statistics(*args, bootstrap=192, seed=i) for i in (87, 87, 89)]
    np.testing.assert_array_equal(b["raw"], a["raw"])
    np.testing.assert_array_equal(b["variance"], c["variance"])
    assert np.any(b["variance"] != d["variance"])
    np.testing.assert_allclose(b["variance"], a["variance"], rtol=0.4)
    assert np.all(b["cross"][:, 7] ** 2 <= b["variance"][:, 7] * b["variance"][:, 8])
