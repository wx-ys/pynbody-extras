"""Smooth-field estimates require independent analytic controls and particle draws."""

import numpy as np
import pytest
from native_helpers import require_native

from benchmarks.compare.adaptive_accuracy import covariance, denoising, galaxy, varying_slope, weak_modes
from benchmarks.compare.adaptive_angular import companion
from benchmarks.compare.adaptive_dynamics import circles, circular_reference, fields, stellar_and_tidal, tracers
from benchmarks.compare.potential_controls import (
    DISK,
    composite_field,
    dehnen_field,
    disk_field,
    disk_sources,
    injected,
    rings,
    sectoral,
    sphere,
    spherical_field,
)
from pynbodyext.kernels.orbit_units import GRAVITY
from pynbodyext.properties import PotentialModel, direct_field, fit_adaptive_potential, potential_quality


@pytest.mark.parametrize("basis,scale,mass", [("plummer", 5.0, 2e8), ("hernquist", 0.05, 1.2e11)])
def test_auto_basis_and_scale_across_dynamical_ranges(basis, scale, mass):
    x, m = sphere(24, basis, scale, mass, quadrature=True)

    def reference(q):
        return spherical_field(q, basis, scale, mass)

    targets = {
        "central": scale * np.array([[1e-4, 0, 0], [0, 0, 0.02], [1e-6, 0, 0.11]]),
        "disk": scale * rings()["bar"],
    }
    validation = scale * np.array([[0.005, 0.01, 0], [0, 0, 2.0], [300.0, 0, 0]])
    specs = [
        {"basis": b, "scale_radius": scale * f, "nmax": 0, "lmax": 0}
        for b in ("hernquist", "plummer")
        for f in (0.5, 1.0, 2.0)
    ]
    fit = fit_adaptive_potential(
        x,
        m,
        targets=targets,
        validation=validation,
        goal="smooth",
        reference=reference,
        candidates=specs,
        limits={"force": 1e-10, "mass": 1e-10, "potential": 1e-10},
    )
    assert fit.quality["passed"]
    assert fit.components[0]["basis"] == basis and fit.components[0]["scale_radius"] == scale
    assert fit.quality["validation"]["regions"]["targets"]["on_axis"] == 1
    assert fit.quality["source"]["all"]["effective_count"] < len(m)
    # Close yet imperfect half-mass estimates are allowed a finite budget.
    x, m = sphere(8192, basis, scale, mass, seed=71)
    auto = fit_adaptive_potential(
        x,
        m,
        targets=targets,
        validation=validation,
        goal="smooth",
        reference=reference,
        candidates="scf",
        limits={"force": 0.12},
    )
    assert auto.components[0]["basis"] == basis and auto.quality["passed"]


def test_radial_truncation_under_a_tight_cap_and_its_inner_limit():
    q = rings()["core"]
    for a, b in zip(dehnen_field(q, 1.0), spherical_field(q, "hernquist"), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13)
    for gamma in (0.5, 1.5):
        result = varying_slope(gamma)
        single, best = result["terms_1"], result["terms_9"]
        assert not single["passed"] and single["force"] > 0.3
        assert best["passed"] and best["force"] < 0.04
        assert best["settings"]["lmax"] == 0 and best["settings"]["nmax"] == 4
        assert best["inner_force"] > 0.2
        high = result["inner_n64"]
        assert high["jacobi_96"] == pytest.approx(high["jacobi_192"], abs=1e-8)
        assert high["jacobi_192"] < 0.04
        assert abs(high["legendre_384"] - high["jacobi_192"]) < abs(high["legendre_96"] - high["jacobi_192"])
        if gamma == 1.5:
            assert best["density"] > 0.15


def test_quadrature_recovers_weak_lopsided_and_rotated_bar_signals():
    fit = weak_modes()
    report = fit.quality
    assert report["passed"] and report["search"]["projections"] == 1
    assert fit.components[0]["symmetry"] == "none"
    assert report["source"]["all"]["statistics"]["protected"][0, 7:9].all()
    for name in ("core", "bar", "disk", "outer"):
        region = report["validation"]["regions"][name]
        for key in ("m1", "m2", "m1_phase", "m2_phase", "force", "potential", "density"):
            assert region[key]["max"] < 5e-8
    axis = report["candidates"][1]["regions"]["bar"]
    assert axis["force"] < 0.04
    assert axis["m1"] == pytest.approx(1.0) and axis["m2"] == pytest.approx(1.0)
    assert not report["candidates"][1]["passed"]


def test_term_cap_reserves_all_six_feasible_sums_for_a_localized_weak_signal():
    # Each group contributes one fifth of the mass. Only the third carries
    # both harmonics. Thus the total has the default analytic sectoral field.
    parts = [sphere(n, "plummer", quadrature=True) for n in (12, 14, 16, 18, 20)]
    parts[2] = injected(b1=0.04, b2=0.07)
    pos = np.vstack([x for x, _ in parts])
    mass = np.concatenate([m for _, m in parts]) / 5
    labels = np.repeat(np.arange(5), [len(m) for _, m in parts])
    components = {f"group{i}": {"selection": labels == i} for i in range(5)}
    fit = fit_adaptive_potential(
        pos,
        mass,
        components=components,
        goal="smooth",
        reference=sectoral,
        targets=rings(),
        validation=rings(0.34),
        candidates=[{"basis": "plummer", "scale_radius": 1.0, "nmax": 0, "lmax": l} for l in (0, 2)],
        max_terms=13,
        max_candidates=6,
        limits={"force": 0.05, "tangential": 0.05, "m1": 0.05, "m2": 0.05},
    )
    q = fit.quality
    assert q["passed"], q["selection"]["failed"]
    assert q["search"]["possible"] == 32 and q["search"]["evaluated"] == 6
    assert q["search"]["budget_replacements"] == 5
    assert len({c["choices"] for c in q["candidates"]}) == 6
    assert all(c["terms"] <= 13 for c in q["candidates"])
    assert q["candidates"][q["selected"]]["choices"] == (0, 0, 1, 0, 0)
    assert q["validation"]["regions"]["bar"]["m2"]["max"] < 1e-8


def test_noise_and_filter_validation_against_independent_realizations():
    stats = covariance(n=512, draws=64)
    for key in ("influence_over_observed", "bootstrap_over_observed"):
        ratio = np.asarray(stats[key])
        assert 0.75 < np.median(ratio) < 1.25
        assert 0.45 < ratio.min() < ratio.max() < 2.25
    for bar in (False, True):
        samples = [denoising(4096, 501 + i, bar=bar) for i in range(5)]

        def median(name, metric, samples=samples):
            return np.median([s[name][metric] for s in samples])

        selected = "protected" if bar else "filtered"
        assert median(selected, "force") < 0.75 * median("raw", "force")
        if bar:
            assert median(selected, "m2") < median("raw", "m2")
            assert median(selected, "m2_phase") < 20.0


def test_smooth_and_particle_goals_diverge_as_softening_changes():
    require_native()
    x, m = injected(18)
    q = rings()["disk"]
    fit = fit_adaptive_potential(
        x,
        m,
        targets=q,
        goal="smooth",
        reference=sectoral,
        candidates={"basis": "plummer", "scale_radius": 1.0, "nmax": 0, "lmax": 2},
    )
    assert fit.quality["passed"] and fit.quality["reference"]["passed"] is None

    def err(eps):
        other = direct_field(x, m, softening=eps, threads=1)
        return potential_quality(fit, q, other)["regions"]["targets"]["force"]["p95"]

    assert err(0.75) > err(0.2) + 0.08


def test_bulge_sheet_halo_resolution_and_grid_replay(tmp_path):
    require_native()
    model = galaxy()
    report = model.quality
    assert report["passed"] and report["selected"] == 3
    assert report["search"]["gravity_samples"] == 41 * 41 * 4
    scf, coarse, medium, fine = report["candidates"]
    assert scf["regions"]["disk"]["vertical"] > 0.4
    assert coarse["regions"]["outer"]["force"] > medium["regions"]["outer"]["force"] > fine["regions"]["outer"]["force"]
    g = report["validation"]["regions"]["disk"]
    assert g["vertical"]["max"] < 0.001 and g["force"]["max"] < 0.0003
    assert g["density"]["p95"] < 0.01 and report["asymptotic_mass"] is None
    q = rings(0.21)["disk"]
    model.save(tmp_path / "composite.npz")
    copy = PotentialModel.load(tmp_path / "composite.npz")
    np.testing.assert_array_equal(model.acceleration(q), copy.acceleration(q))
    assert potential_quality(copy, q, composite_field)["passed"]
    with pytest.raises(ValueError, match="domain|outside"):
        copy.acceleration([6.1, 0.0, 0.0])


def test_finite_sheet_converges_toward_exact_softened_force():
    require_native()
    q = rings(0.34)["disk"]
    a = disk_field(q)[1]

    def error(n, na):
        x, m = disk_sources(n, na)
        numerical = direct_field(x, m, softening=DISK[2], threads=1)
        return np.linalg.norm(a - np.asarray(numerical(q)[1])) / np.linalg.norm(a)

    assert error(128, 192) < 0.05 * error(48, 64)


def test_circular_tracers_have_analytic_energy_and_tidal_reference():
    q, omega, tide = circular_reference()
    phi, a, rho = composite_field(q)
    np.testing.assert_allclose(a, -q * omega[:, None] ** 2, rtol=2e-14)
    np.testing.assert_allclose(-np.trace(tide, axis1=1, axis2=2), 4 * np.pi * GRAVITY * rho)
    h = 1e-6
    jac = np.stack([(composite_field(q + d)[1] - composite_field(q - d)[1]) / (2 * h) for d in np.eye(3) * h], axis=2)
    np.testing.assert_allclose(jac, tide, rtol=1e-8, atol=1e-8)
    s, target = tracers()
    x, v = np.asarray(s["pos"]), np.asarray(s["vel"])
    ref = phi + 0.5 * (q[:, 0] * omega) ** 2
    energy = composite_field(x)[0] + 0.5 * (v * v).sum(axis=1)
    states = len(x) // len(q)
    np.testing.assert_allclose(energy, np.repeat(ref, states))
    np.testing.assert_allclose(v[:, 1] / np.repeat(omega * q[:, 0], states), target)


@pytest.mark.slow
def test_resolution_affects_circularity_labels_and_tides_despite_step_convergence():
    require_native()
    models = dict(fields())
    proxy, coarse, best = [stellar_and_tidal(models[k]) for k in ("scf", "coarse", "adaptive")]
    assert best["accepted"] and not coarse["accepted"] and not proxy["accepted"]
    assert best["valid"] == best["stellar_count"] == 105
    assert best["epsilon_p95"] < 1e-6 and best["label_difference"] == 0
    assert proxy["label_difference"] > 0 and proxy["epsilon_p95"] > 1e-3
    assert proxy["step_change_p95"] < 1e-8 and proxy["tidal_p95"] > 0.5
    assert best["tidal_p95"] < 0.02 < coarse["tidal_p95"]
    track = circles(models["adaptive"], 768, 0.2)
    assert track["finite_xy"] == 7 and track["frequency_p95"] < 1e-3
    assert track["phase_max"] < 0.1 and track["energy_max"] < 1e-6


@pytest.mark.parametrize("eps,expected", [(0.25, 128), (0.5, 96)])
def test_resolve_a_localized_companion_without_growing_the_default_search(eps, expected):
    require_native()
    result = companion(eps, 384)
    assert result["passed"] and result["selected_m"] == expected
    assert result["work"]["gravity_samples"] == 23 * 9 * 384
    assert result["work"]["gravity_queries"] == (22 * 384 + 1) * 9
    assert result["independent_max"] < 1e-9
    first, *_, last = result["orders"]
    assert first["force"] < 0.03 and first["tangential"] > 0.5
    assert last["force"] < 0.003 and last["tangential"] < 0.08
    assert 0 < last["minimum"] <= last["rms"] < first["rms"] / 10
    assert last["m2_phase"] < 0.01
