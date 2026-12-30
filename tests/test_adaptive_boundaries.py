"""Selection safeguards in the presence of zeros, costs, sparse audits and masks."""

import numpy as np
import pytest
from native_helpers import require_native
from test_adaptive_potential import scf, sphere, targets, truth
from test_potential_quality import monopole, ring

from pynbodyext.properties import fit_adaptive_potential, potential_quality, potential_targets


def test_automatic_targets_respect_weighted_selections_including_exclusions():
    x = [[0.5, 0, 0], [2.0, 0.0, 0.0], [50.0, 0.0, 0.0]]
    parts = {"disk": {"selection": [True, False, False], "weight": 5.0}, "halo": {"selection": [False, True, False]}}
    fit = fit_adaptive_potential(
        x, [1.0, 3.0, 1000.0], goal="smooth", reference=truth, candidates=scf(0, 0), components=parts, targets="disk"
    )
    np.testing.assert_allclose(fit.quality["targets"]["disk"], potential_targets(0.5)["disk"])
    assert fit.quality["excluded_count"] == 1


def test_an_all_axis_check_skips_only_implicit_cylindrical_limits():
    q = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    assert potential_quality(monopole(), q, truth)["passed"]
    assert not potential_quality(monopole(), q, truth, limits={"tangential": 0.2})["passed"]
    assert not potential_quality(monopole(), q, truth, limits={"m2": 0.2})["passed"]


def test_angular_limits_fail_if_one_resolved_ring_loses_its_mode():
    from pynbodyext.analysis.potential_quality import _score
    from pynbodyext.kernels.field_diagnostics import residuals

    rings = np.vstack([ring(np.exp(0.5e-11)), ring(2.0)])
    phi, a = truth(rings)
    phi = phi.copy()
    theta = np.arctan2(rings[:, 1], rings[:, 0])
    a[:, :2] += 2 * np.sin(2 * theta)[:, None] * np.stack((-rings[:, 1], rings[:, 0]), axis=1)
    degraded = a.copy()
    degraded[32:] = truth(rings[32:])[1]
    r = residuals(rings, phi, degraded, phi, a, 0.0)
    assert r["m2"]["count"] == 2 and r["m2_phase"]["count"] == 1
    assert not _score({"bar": r}, {"bar": {"m2_phase": 1.0}}, None)["passed"]


def test_unseen_validation_regions_get_local_limits_without_influencing_selection():
    x, m = sphere(500)
    q = targets()
    fit = fit_adaptive_potential(
        x,
        m,
        targets=q,
        goal="smooth",
        reference=truth,
        validation={"outer": [[1.0, 0.0, 7.0]]},
        candidates=scf(0, 0),
        limits={"force": 0.05, "outer": {"force": 1e-11}},
    )
    assert fit.quality["selection"]["passed"] and not fit.quality["validation"]["passed"]
    with pytest.raises(ValueError, match="region"):
        fit_adaptive_potential(
            x,
            m,
            targets=q,
            goal="smooth",
            reference=truth,
            candidates=scf(0, 0),
            limits={"force": 0.05, "unknown": {"force": 0.3}},
        )


def test_particle_solver_audit_is_stratified_for_selection_and_holdout():
    require_native()
    x, m = sphere(1000)
    fit = fit_adaptive_potential(
        x,
        m,
        targets=targets(),
        validation=targets(11, 0.31),
        softening=0.3,
        candidates=scf(1, 1),
        reference_theta=0.55,
        reference_checks=3,
    )
    audit = fit.quality["reference"]
    assert audit["check_count"] == 18
    assert set(audit["validation"]) == set(audit["selection"]) == set(targets())
    checks = [v for group in ("selection", "validation") for v in audit[group].values()]
    assert all(v["force"]["count"] == 3 for v in checks)
    assert audit["passed"] == all(v["passed"] for v in checks)


def test_singleton_central_mass_cannot_claim_a_noise_measurement():
    fit = fit_adaptive_potential(
        [[0.0, 0.0, 0.0]],
        [1e9],
        goal="smooth",
        reference=truth,
        targets=[[0.1, 0.0, 0.2]],
        candidates=scf(3, 3, shrinkage=2.0),
    )
    src = fit.quality["source"]["all"]
    assert not src["noise_available"]
    assert not src["statistics"]["noise_dominated"].any()
    np.testing.assert_array_equal(src["statistics"]["gain"], np.ones((4, 16)))


def test_validation_outside_a_bounded_winner_is_a_domain_error():
    require_native()
    from test_adaptive_potential import grid

    x, m = sphere(30)
    with pytest.raises(ValueError, match="domain|outside"):
        fit_adaptive_potential(
            x, m, targets=[[0.5, 0.0, 0.0]], validation=[[4.0, 0.0, 0.0]], softening=0.4, candidates=grid()
        )


def test_tight_candidate_budget_keeps_affordable_off_diagonal_models():
    x, m = sphere(201)
    select = np.arange(len(m)) < 85
    # Equal length menus previously produced diagonal-only samples and
    # completely missed the only affordable mixed-scale pair.
    components = {
        "central": {"selection": select, "candidates": [scf(4, 2), scf(0, 0)]},
        "extended": {"selection": ~select, "candidates": [scf(0, 0), scf(4, 2)]},
    }
    opts = {"targets": targets(), "goal": "smooth", "reference": truth, "components": components}
    model = fit_adaptive_potential(x, m, max_candidates=2, max_terms=2, **opts)
    assert model.quality["candidates"][0]["choices"] == (1, 0)
    assert model.quality["search"]["evaluated"] == 1
    with pytest.raises(ValueError, match="max_terms"):
        fit_adaptive_potential(x, m, max_candidates=2, max_terms=1, **opts)


def test_a_phase_budget_cannot_certify_an_undersampled_angular_field():
    x, m = sphere(1000)
    q = targets(size=5)
    model = fit_adaptive_potential(
        x,
        m,
        targets=q,
        goal="smooth",
        reference=truth,
        candidates=scf(3, 4),
        limits={"force": 1e5, "m2": 1e5, "tangential": 1e5},
    )
    g = model.quality["selection"]["regions"]["bar"]
    assert g["ring_nphi_min"] == 5 and g["aliasing_risk"]
    assert not model.quality["passed"]
    # A sufficiently populated ring resolves the same finite expansion.
    rich = potential_quality(model, targets(size=16), truth, limits={"m2": 1e5})
    assert rich["passed"] and not rich["regions"]["bar"]["aliasing_risk"]


def test_absolute_and_angular_budgets_convert_units_explicitly():
    q = ring()
    report = potential_quality(monopole(), q, truth, limits={"direction": "0.01 rad", "absolute": "1 m^2 s^-2 pc^-1"})
    assert report["passed"]
    assert report["limits"]["targets"]["direction"] == pytest.approx(0.01 * 180 / np.pi)
    assert report["limits"]["targets"]["absolute"] == pytest.approx(0.001)


def test_particle_reference_can_have_its_own_torque_and_phase_requirements():
    require_native()
    x, m = sphere(1200)
    budget = {"force": 0.01, "m2": 0.002, "m2_phase": ".002 rad", "tangential": 0.01}
    kw = {"targets": targets(), "softening": 0.24, "candidates": scf(1, 1), "reference_limit": budget}
    sparse = fit_adaptive_potential(x, m, reference_checks=4, **kw)
    assert not sparse.quality["reference"]["passed"]
    assert ("bar", "m2") in sparse.quality["reference"]["failed"]["selection"]
    complete = fit_adaptive_potential(x, m, reference_checks=20, **kw)
    check = complete.quality["reference"]
    assert check["passed"] and check["selection"]["bar"]["m2_phase"]["p95"] < 1e-8
    assert check["tolerance"]["m2_phase"] == pytest.approx(np.degrees(0.002))
    with pytest.raises(ValueError, match="reference_limit"):
        fit_adaptive_potential(x, m, **(kw | {"reference_limit": {"mass": 0.01}}))


def test_auto_reference_uses_selection_only_then_audits_the_unseen_region():
    require_native()
    xyz, mass = sphere(26000)
    kwargs = {
        "targets": targets(8),
        "softening": 0.15,
        "candidates": scf(0, 0),
        "reference_checks": 8,
        "reference_theta": "auto",
        "reference_limit": {"force": 0.2, "m2": 2.0},
    }
    # Requiring full rings makes the non-ring validation audit fail. It must
    # never tune the reference or select a different model on this evidence.
    fit = fit_adaptive_potential(xyz, mass, **kwargs)
    held = fit_adaptive_potential(xyz, mass, validation={"orbit": [[0.25, -0.2, 1.0]]}, **kwargs)
    first, second = fit.quality["reference"], held.quality["reference"]
    assert first["kind"] == second["kind"] == "tree"
    assert first["calibration"] == second["calibration"]
    assert first["passed"] and not second["passed"] and not held.quality["passed"]
    assert first["calibration"][-1]["theta"] == first["theta"]
    assert first["calibration"][-1]["passed"]
    assert held.quality["options"]["reference_theta"] == "auto"
    assert held.quality["selected"] == fit.quality["selected"]
    # Almost exact tolerances require all opening attempts, then direct.
    strict = fit_adaptive_potential(xyz, mass, **(kwargs | {"reference_limit": 1e-10, "multipole_order": 0}))
    audit = strict.quality["reference"]
    assert audit["kind"] == "direct" and audit["passed"]
    assert [trial["theta"] for trial in audit["calibration"]] == [0.5, 0.25, 0.125]
    assert all(not trial["passed"] for trial in audit["calibration"])
    small = fit_adaptive_potential(xyz[:500], mass[:500], **kwargs)
    assert small.quality["reference"]["theta"] == 0.0 and not small.quality["reference"]["calibration"]


def test_infeasible_fit_skips_all_reference_work():
    def expensive(points):
        pytest.fail("an infeasible plan should not evaluate its reference")

    with pytest.raises(ValueError, match="max_terms"):
        fit_adaptive_potential(
            *sphere(1024), targets=targets(), goal="smooth", reference=expensive, max_terms=1, candidates=scf(1, 1)
        )


def test_central_mass_is_the_exact_softened_monopole_not_a_delta_projection(tmp_path):
    require_native()
    from pynbodyext.properties import PotentialModel, fit_potential

    q = np.array([[0, 0, 0], [1e-6, 0, 0], [0, 0, 0.15], [20, 0, 0]])
    eps = 0.12
    x, m = np.zeros((2, 3)), [2e8, 8e8]
    projected = fit_potential(x, m, basis="plummer", scale_radius=eps, nmax=0, lmax=0)
    assert projected.components[0]["coefficients"][0, 0] == pytest.approx(16e9 / (3 * np.pi))
    fit = fit_adaptive_potential(
        x,
        m,
        targets=q,
        softening=[eps, eps],
        max_terms=1,
        step=1e-5,
        limits={"force": 1e-12, "density": 1e-8, "tidal": 1e-7, "mass": 1e-15},
    )
    record = fit.quality
    assert record["source"]["all"]["settings"] == {"kind": "central_mass"}
    assert record["passed"] and not record["source"]["all"]["noise_available"]
    assert record["search"]["projections"] == record["search"]["gravity_samples"] == 0
    assert record["candidates"][0]["terms"] == 1
    assert fit.components[0]["coefficients"].item() == 1e9
    path = tmp_path / "centre.npz"
    fit.save(path)
    assert PotentialModel.load(path).coefficient_difference(fit)[0].item() == 0
    explicit = fit_adaptive_potential(x, m, targets=q, softening=eps, candidates=scf(0, 0, scale_radius=eps))
    with pytest.raises(ValueError, match="basis"):
        fit.coefficient_difference(explicit)


@pytest.mark.parametrize("offset,kernel,eps", [(1e-14, "plummer", 0.1), (0, "spline", 0.1), (0, "plummer", [0.1, 0.2])])
def test_central_mass_rejects_displaced_sources_or_incompatible_softening(offset, kernel, eps):
    with pytest.raises(ValueError, match="central_mass"):
        fit_adaptive_potential(
            [[0.0, 0.0, 0.0], [0.0, 0.0, offset]],
            [2.0, 3.0],
            targets=[[0.1, 0.3, 0.2]],
            softening=eps,
            kernel=kernel,
            candidates={"kind": "central_mass"},
        )


def test_central_mass_combines_with_an_independently_fitted_halo():
    x, m = sphere(256)
    x[0] = 0.0
    rows = np.arange(len(x)) == 0
    model = fit_adaptive_potential(
        x,
        m,
        targets=targets(),
        goal="smooth",
        reference=truth,
        components={
            "bh": {"selection": rows, "softening": 0.05, "weight": 2.0},
            "halo": {"selection": ~rows, "candidates": scf(2, 0)},
        },
    )
    assert model.quality["source"]["bh"]["settings"]["kind"] == "central_mass"
    assert model.quality["source_mass"] == pytest.approx(sum(m) + m[0])
    assert model.quality["search"]["projections"] == 1


def test_force_budget_cannot_treat_the_cusp_origin_as_a_resolved_zero():
    model = monopole()
    model.components[0]["basis"] = "hernquist"
    q = np.zeros((1, 3))
    phi, a = model.evaluate(q)
    # The analytic one-sided forces have opposite limits despite the zero convention.
    sides = model.acceleration([[1e-8, 0, 0], [-1e-8, 0, 0]])
    assert sides[0, 0] < 0 < sides[1, 0] and not a.any()
    result = potential_quality(model, q, (phi, a), limits={"force": 0.1, "potential": 0.01})
    assert result["regions"]["targets"]["cusp_origin"] == 1
    assert result["failed"] == (("targets", "force"),)
    assert result["score"] is None
    assert potential_quality(model, q, (phi, a), limits={"potential": 0.01})["passed"]


@pytest.mark.parametrize("order", [1, 2])
def test_a_nonzero_harmonic_without_a_reference_scale_cannot_disappear(order):
    from pynbodyext.analysis.potential_quality import _score
    from pynbodyext.kernels.field_diagnostics import residuals

    q = np.vstack((ring(), ring(2.0)))
    phi = np.ones(len(q))
    truth = np.zeros_like(q)
    a = truth.copy()
    x, y = q[32:, :2].T / 2
    a[32:, :2] = np.sin(order * np.arctan2(y, x))[:, None] * np.stack((-y, x), axis=1)
    key = f"m{order}"
    report = residuals(q, phi, a, phi, truth, 0.0)
    assert report[key + "_absolute"]["max"] == pytest.approx(1.0)
    assert report[key]["count"] == 1
    assert _score({"r": report}, {"r": {key: 0.01}}, None)["missing"] == 1
    finite = residuals(q, phi, a, phi, truth, 0.1)
    assert finite[key]["max"] == pytest.approx(10.0)
    assert _score({"r": finite}, {"r": {key: 0.01}}, None)["missing"] == 0
