"""Analytic controls independent of the integration and sparse occupation implementations."""

import numpy as np
import pytest
from scipy.linalg import expm

from pynbodyext import viz
from pynbodyext.analysis import schwarzschild as sc
from pynbodyext.kernels.orbit_units import KPC_PER_MYR


@pytest.mark.parametrize("pattern", [-24.0, 0.0, 24.0])
def test_rotating_triaxial_oscillator_exact_figure_solution_and_signed_moments(pattern):
    k = np.diag([85.0**2, 116.0**2, 155.0**2])

    def field(q):
        return 0.5 * np.sum(q * (q @ k), axis=1), -q @ k

    x0 = np.array([1.3, -0.25, 0.1])
    u0 = np.array([10.0, 62.0, -18.0])
    j = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 0]])
    lz = np.cross(x0, u0)[2]
    ej = 0.5 * (u0 @ u0 + x0 @ k @ x0) - pattern * lz
    # Specify the direction of the velocity relative to the bar.
    s = sc.start_space(field, x0, ej, direction=u0 - pattern * j @ x0, phase=0.73, start=-17.0, pattern_speed=pattern)
    lib = sc.build_library(field, s, dt=0.2, steps=1024, stride=4, method="yoshida4", max_samples=None)
    assert lib.valid[0] and lib.invariant == ("jacobi" if pattern else "energy")
    assert lib.jacobi[0] == pytest.approx(ej)
    assert lib.max_relative_error[0] < 1.0e-6
    # Exact linear solution with u = inertial velocity resolved along figure axes.
    generator = np.block([[-pattern * j, np.eye(3)], [-k, -pattern * j]])
    t = (np.asarray(lib.time) + 17.0) * KPC_PER_MYR
    exact = np.array([expm(generator * dt) @ np.r_[x0, u0] for dt in t])
    x, u = exact[:, :3], exact[:, 3:]
    np.testing.assert_allclose(lib.replay().position, x, atol=3.0e-6)
    np.testing.assert_allclose(lib.replay().velocity, u, atol=4.0e-4)
    energy = 0.5 * (np.sum(u * u, axis=1) + np.sum(x * (x @ k), axis=1))
    if pattern:
        assert np.ptp(energy) > 0.05 * abs(ej)
    np.testing.assert_allclose(energy - pattern * np.cross(x, u)[:, 2], ej, rtol=1.0e-12)
    camera = viz.Camera([0, 0, 0], [0, 1, 0], 20.0, 20.0, 1)
    view = lib.project(camera, systemic_velocity=3.0)
    maps = view.predict([2.0])
    los = u[:, 1] - 3.0

    # The endpoint half weights are known analytically for this clock.
    def mean(a):
        return 0.5 * np.mean(a[1:] + a[:-1])

    np.testing.assert_allclose(maps.Fv, 2 * mean(los), atol=1.0e-4)
    np.testing.assert_allclose(maps.Fv2, 2 * mean(los**2), rtol=2.0e-6)
    raw = lib.replay(inertial=True)
    first = view.observe(raw.position[:1], raw.velocity[:1], [1.0], epoch=-17.0)
    assert first.velocity[0, 0] == pytest.approx(u0[1] - 3.0)
    if pattern:
        assert abs(mean(los) - mean(los - pattern * x[:, 0])) > 0.1


def harmonic(q):
    return 5000 * (q * q).sum(1), -10000 * q


def rings(mu, radius, angle):
    r, phi = np.broadcast_arrays(radius[:, None], angle[None, :])
    x, y = (r * np.cos(phi)).ravel(), (r * np.sin(phi)).ravel()
    z = np.zeros_like(x)
    q = np.column_stack((x, y, z))
    v = np.column_stack((-y, x, z)) * 100.0 * np.repeat(mu, len(angle))[:, None]
    return q, v


def test_independent_counterrotating_rings_moments_losvd_and_held_out_view():
    # A target sampled at continuous analytic phases, independent of the integration clock.
    radii = np.repeat([0.6, 1.2, 1.8], 2)
    sense = np.tile([1.0, -1.0], 3)
    actual = np.array([0.12, 0.07, 0.26, 0.08, 0.35, 0.12])
    angles = 2 * np.pi * (np.arange(8192) + 0.5) / 8192
    real = rings(sense, radii, angles)
    mass = np.repeat(actual / len(angles), len(angles))
    launch = sc.start_space(
        harmonic, radii[:, None] * [1.0, 0, 0], 1.0e4 * radii**2, lz=100 * radii**2 * sense, angle=0.0
    )
    dt = 2 * np.pi / (100 * KPC_PER_MYR * 1024)
    lib = sc.build_library(harmonic, launch, dt=dt, steps=2048, method="yoshida4", max_samples=None)
    np.testing.assert_allclose(lib.circularity, sense, atol=2.0e-8)
    detector = viz.Camera([0, 0, 0], [0, 1, 0], (3.2, 1.0), 5.0, (19, 1), north=[0, 0, 1])
    ratios = np.repeat([1.0, 2.0, 3.0], 2)
    view = lib.project(detector, velocity_edges=np.linspace(-190.0, 190.0, 20), psf=[[1, 2, 1]], mass_to_light=ratios)
    target = view.observe(*real, mass / np.repeat(ratios, len(angles)))
    hold = lib.project(viz.Camera([0, 0, 0], [0, 0.6, 0.8], (4.0, 4.0), 6.0, (8, 8)))
    second = hold.observe(*real, mass)
    validation = hold.constraint("Fv", second, error=1.0)
    assert view.outside[-1] > 0.25 and view.psf_loss[-1] > 0
    rows = [view.constraint(k, target, error=e) for k, e in (("F", 1.0), ("Fv", 100.0), ("Fv2", 1.0e4))]
    for design in (rows, [view.constraint("losvd", target)]):
        fit = lib.fit(*design, total_mass=1.0)
        assert fit.diagnostics["rank"] == len(actual)
        np.testing.assert_allclose(fit.weights, actual, atol=0.005)
        assert fit.score(validation) < 0.06
        sky = hold.predict(fit)
        assert float(sky.Fv2.sum()) == pytest.approx(0.5 * 0.6**2 * (actual @ (100 * radii) ** 2), rel=0.01)
        assert abs(float(sky.Fv.sum())) < 1.0e-6
        assert np.nanmax(np.asarray(sky.dispersion)) > 10
        assert view.predict(fit).budget["total"] == pytest.approx(actual @ (1 / ratios), rel=0.01)


def test_launch_and_callback_versions_and_integral_are_verified():
    s = sc.start_space(harmonic, [1, 0, 0], 1.0e4, field_id="harmonic/100")
    options = {"dt": 0.2, "steps": 48}
    ref = sc.build_library(harmonic, s, field_id="harmonic/100", **options)
    with pytest.raises(ValueError, match="same potential"):
        sc.build_library(harmonic, s, field_id="harmonic/95", **options)

    def different_zero(q):
        phi, a = harmonic(q)
        return phi + 5.0, a

    with pytest.raises(ValueError, match="launch surface"):
        sc.build_library(different_zero, s, field_id="harmonic/100", **options)
    plain = sc.orbit_starts(s.position, s.velocity)
    other = sc.build_library(harmonic, plain, field_id="harmonic/100", **options)
    assert ref.signature != other.signature
    assert sc.build_library(harmonic, plain, field_id="v2", **options).signature != other.signature


@pytest.mark.slow
def test_stationary_rotating_distribution_against_analytic_unseen_detector(tmp_path):
    from examples.schwarzschild_rotating import LIGHT, MASS, SIGMA, run

    output = tmp_path / "rotating"
    comparison = run(output)
    assert np.isfinite(comparison.validation_chi2).all()
    lib = sc.OrbitLibrary.load(output / "library.h5", lazy=True)
    assert np.max(lib.max_relative_error) < 1e-5
    cells = sc.OrbitContributions.load(output / "cells.h5", lazy=True)
    with np.load(output / "analytic.npz") as target:
        # Detector is finite. Its left and right halves have opposite streaming.
        assert target["end_F"].sum() < LIGHT
        assert target["end_Fv"][:, :5].sum() > 0
        np.testing.assert_allclose(target["end_Fv"], -target["end_Fv"][:, ::-1], rtol=1e-10)
        for mode in ("density", "moments", "losvd"):
            fit = sc.WeightFit.load(output / f"fit-{mode}.h5")
            assert fit.solver_check["criterion"] == "simplex_gap"
            assert fit.solver_check["gap"] <= 4 * np.sqrt(fit.tolerance) * fit.objective
            predicted = sc.OrbitMaps.load(output / f"prediction-{mode}.h5")
            intrinsic = np.asarray(cells.predict(fit).F)
            assert np.abs(intrinsic - target["mass"]).sum() < 0.04 * MASS
            assert np.abs(np.asarray(predicted.Fv) - target["end_Fv"]).sum() < 0.065 * LIGHT * SIGMA
            assert np.abs(np.asarray(predicted.losvd) - target["end_losvd"]).sum() < 0.15 * LIGHT
