"""Nonnegative inversion, covariance, hard feasibility and unidentifiable mixtures."""

import numpy as np
import pytest
from pynbody.array import SimArray
from scipy import sparse
from scipy.optimize import nnls

from pynbodyext.analysis.schwarzschild import (
    InfeasibleConstraints,
    OrbitComparison,
    OrbitConstraint,
    WeightFit,
    build_library,
    compare_fits,
    fit_weights,
    fraction_bounds,
    orbit_starts,
    smoothness,
)
from pynbodyext.util.camera import Camera


def trivial(q):
    return np.full(len(q), -1e4), np.zeros_like(q)


def observations(path=None):
    starts = orbit_starts(
        [[-1, 0, 0], [0, 0, 0], [0, 0, 0], [1, 0, 0], [2, 0, 0]],
        [[0, 0, 10], [0, 0, -20], [0, 0, 20], [0, 0, 30], [0, 0, 70]],
        ids=np.arange(5, dtype=np.uint64) + 2**63,
    )
    lib = build_library(trivial, starts, dt=0.1, steps=32, batch_size=2)
    cam = Camera([0, 0, 0], [0, 0, 1], (3, 1), 1, (3, 1))
    return lib, lib.project(cam, velocity_edges=[-30, 0, 15, 21, 35], path=path)


@pytest.mark.parametrize("scale", [1.0, 1e10])
@pytest.mark.parametrize("solver", ["projected", "slsqp"])
def test_planted_losvd_and_mass_scale(scale, solver, tmp_path):
    lib, block = observations(tmp_path / "obs.h5")
    truth = np.array([0.1, 0.2, 0.4, 0.05, 0.25]) * scale
    # An instantaneous, independently deposited target including the off-detector orbit.
    target = block.observe(lib.starts.position, lib.starts.velocity, truth)
    c = block.constraint("losvd", target, error=scale * 0.01)
    f = lib.fit(c, total_mass=scale, solver=solver)
    assert f.weights.units.ratio("Msol") == 1
    np.testing.assert_allclose(f.weights, truth, atol=scale * 2e-8, rtol=0.0)
    assert f.weights.sum() == pytest.approx(scale, rel=1e-12)
    assert f.chi2 < 1e-9 and f.penalty == 0
    assert f.diagnostics["rank"] == 5 and f.diagnostics["nullity"] == 0
    assert f.diagnostics["uncovered"].tolist() == [False] * 4 + [True]
    assert f.family_fractions == {"unclassified": pytest.approx(1.0)}
    np.testing.assert_array_equal(f.source_ids, lib.starts.ids)
    np.testing.assert_allclose(f.residual_map("losvd"), 0, atol=scale * 2e-8)
    assert f.score(c) == pytest.approx(f.chi2, abs=1e-9)
    assert lib.resample(f, 70).mass.sum() == pytest.approx(scale)
    assert block.predict(f).budget["outside"] == pytest.approx(0.25 * scale)
    f.save(tmp_path / "fit.h5")
    loaded = WeightFit.load(tmp_path / "fit.h5")
    np.testing.assert_array_equal(loaded.weights, f.weights)
    np.testing.assert_array_equal(loaded.residual_map("losvd"), f.residual_map("losvd"))
    assert loaded.signature == f.signature


def test_rank_null_space_and_family_bounds_identical_columns():
    a = OrbitConstraint([[1, 0, 0], [0, 1, 1]], [0.25, 0.75], error=[0.2, 0.1])
    f = fit_weights(a, total_mass=1)
    diag = f.diagnostics
    assert diag["rank"] == 2 and diag["nullity"] == 1
    np.testing.assert_allclose(a.matrix @ diag["null_space"], 0, atol=1e-12)
    assert diag["max_abs_cosine"] == pytest.approx(1.0)
    assert diag["correlated_pairs"].tolist() == [[1, 2]]
    support = [False, True, False]
    bounds = fraction_bounds(support, a, total_mass=1)
    assert bounds.lower == 0 and bounds.upper == pytest.approx(0.75)
    for w in (bounds.lower_weights, bounds.upper_weights):
        np.testing.assert_allclose(a.matrix @ np.asarray(w), a.target)
        assert w.sum() == pytest.approx(1)
    looser = fraction_bounds(support, a, total_mass=1, tolerance=1)
    assert looser.upper == pytest.approx(0.85)
    prior = fit_weights(a, total_mass=1, regularization=10, prior=[0.25, 0.75, 0])
    assert prior.weights[1] == pytest.approx(0.75, rel=1e-6)
    assert prior.diagnostics["nullity"] == 1
    assert prior.signature != f.signature


@pytest.mark.parametrize("method", ["auto", "nnls", "projected"])
def test_whitening_agrees_with_dense_solution_and_keeps_penalty_separate(method):
    rng = np.random.default_rng(337)
    design = rng.normal(size=(19, 9))
    data = rng.normal(size=19)
    c = rng.normal(size=(19, 19))
    cov = c @ c.T + np.eye(len(c)) * 3
    prior = np.ones(9) * 0.1
    reg = smoothness([[i, i + 1] for i in range(8)], 9)
    l = np.linalg.cholesky(cov)
    matrix = np.vstack([np.linalg.solve(l, design), 2 * reg.toarray()])
    y = np.r_[np.linalg.solve(l, data), 2 * (reg @ prior)]
    expected = nnls(matrix, y)[0]
    a = OrbitConstraint(design, data, covariance=cov)
    f = fit_weights(a, solver=method, regularization=4, penalty=reg, prior=prior)
    np.testing.assert_allclose(f.weights, expected, atol=3e-8)
    residual = design @ np.asarray(f.weights) - data
    assert f.chi2 == pytest.approx(residual @ np.linalg.solve(cov, residual))
    assert f.penalty == pytest.approx(4 * np.linalg.norm(reg @ (expected - prior)) ** 2, rel=1e-6)
    assert f.objective == pytest.approx(np.linalg.norm(matrix @ expected - y) ** 2)


def test_hard_redundancy_and_infeasible_are_distinct_from_poor_fit():
    target = OrbitConstraint([[0, 1, 0], [0, 0, 1]], [1, 1], error=0.1)
    # Third equation is the sum of the first two, with very different numerical units.
    exact = OrbitConstraint([[2.0, 0, 0], [0, 1, 1], [2e8, 1e8, 1e8]], [4.0, 3.0, 7e8], hard=True, name="density")
    f = fit_weights(target, exact, total_mass=5.0)
    np.testing.assert_allclose(f.weights, [2, 1.5, 1.5], atol=1e-7)
    assert f.chi2 == pytest.approx(50)
    assert f.residuals["density"]["chi2"] is None
    with pytest.raises(InfeasibleConstraints):
        fit_weights(target, exact, total_mass=4.0)
    with pytest.raises(InfeasibleConstraints):
        fit_weights(OrbitConstraint([[0, 0]], [1], hard=True))
    with pytest.raises(InfeasibleConstraints):
        fraction_bounds([True, False], OrbitConstraint([[1, 1]], [3]), total_mass=1)
    with pytest.raises(ValueError, match="hard"):
        fit_weights(target, solver="nnls", total_mass=5.0)
    with pytest.raises(ValueError, match="hard"):
        OrbitConstraint([[1]], [2.0], hard=True, error=1.0)


def test_total_light_is_independent_of_total_mass():
    lib, sky = observations()
    light = lib.project(Camera.from_dict(sky.geometry["camera"]), mass_to_light=[1, 2, 3, 4, 5])
    w = np.array([1.0, 1.0, 0.5, 1.2, 0.1])
    data = sky.constraint("F", sky.predict(w))
    luminosity = light.predict(w)
    mass = SimArray(w.sum(), "Msol")
    result = lib.fit(data, light.total(luminosity.budget["total"]), total_mass=mass)
    np.testing.assert_allclose(result.weights, w, atol=2.0e-6)
    with pytest.raises(InfeasibleConstraints):
        lib.fit(data, light.total(4 * float(mass.sum())), total_mass=mass)
    from pynbody.units import UnitsException

    with pytest.raises(UnitsException):
        light.total(mass)
    coupled = lib.fit(data, light.constraint("F", luminosity, name="light"), total_mass=mass)
    np.testing.assert_allclose(coupled.weights, w, atol=2.0e-6)


def test_streamed_normal_equations_and_selected_residual_map(tmp_path):
    lib, block = observations(tmp_path / "obs.h5")
    w = np.array([0.1, 0.2, 0.4, 0.05, 0.25])
    target = block.predict(w)
    mask = np.array([[False, True, True]])
    c = block.constraint("F", target, mask=mask, error=0.1, stream=True)
    d = block.constraint("Fv", target, error=1.0, stream=True)
    f = lib.fit(c, d, total_mass=1.0, tolerance=1e-8)
    np.testing.assert_allclose(f.weights, w, atol=3e-6)
    assert np.isnan(f.residual_map("F")[0, 0])
    assert f.diagnostics["method"] == "streamed_dimension_bound"
    assert f.diagnostics["rank"] is None
    assert f.score(block.constraint("Fv2", target, error=10)) < 1e-8
    with pytest.raises(ValueError, match="Materialize"):
        lib.fit(block.constraint("F", target, hard=True, stream=True))


def test_ineligible_orbits_are_not_reintroduced_and_ties_are_explicit():
    valid = np.array([True, False, True])
    con = OrbitConstraint(np.eye(3), [1, 2, 3], valid=valid)
    np.testing.assert_allclose(fit_weights(con).weights, [1, 0, 3])
    np.testing.assert_allclose(fit_weights(con, groups=[1, 1, 0]).weights, [0, 0, 3])
    with pytest.raises(InfeasibleConstraints):
        fit_weights(con, groups=[1, 1, 1])
    data = OrbitConstraint(np.eye(3), [1, 2, 3])
    np.testing.assert_allclose(fit_weights(data, groups=[2, 0, 1]).weights, [1, 2, 3])
    paired = fit_weights(data, groups=[1, 1, 0])
    np.testing.assert_allclose(paired.weights, [1.5, 1.5, 3])
    assert paired.bundle_index.tolist() == [1, 1, 0]


def test_custom_solver_failure_and_signature():
    data = OrbitConstraint([[1, 0], [0, 1]], [1, 2])

    def exact(problem):
        return problem.target

    f = fit_weights(data, solver=exact, solver_id="known-v1", total_mass=3)
    np.testing.assert_array_equal(f.weights, [1, 2])
    assert f.signature != fit_weights(data, solver=exact, solver_id="known-v2", total_mass=3).signature
    with pytest.raises(RuntimeError, match="hard"):
        fit_weights(data, solver=exact, solver_id="known", total_mass=2)
    with pytest.raises(ValueError, match="nonnegative"):
        fit_weights(data, solver=lambda p: -p.target, solver_id="wrong")
    with pytest.raises(ValueError, match="solver_id"):
        fit_weights(data, solver=exact)
    with pytest.raises(RuntimeError, match="converge"):
        fit_weights(data, solver="projected", max_iter=1)
    with pytest.raises(ValueError, match="distinct"):
        fit_weights(data, data)


def test_weight_comparisons_require_same_library(tmp_path):
    lib, block = observations()
    target = block.predict(np.ones(5))
    c = block.constraint("F", target)
    f = lib.fit(c, total_mass=5)
    other = build_library(trivial, lib.starts, dt=0.1, steps=16)
    b = other.project(Camera.from_dict(block.geometry["camera"]), velocity_edges=[-30, 0, 15, 21, 35])
    with pytest.raises(ValueError, match="different"):
        other.fit(c)
    with pytest.raises(ValueError, match="different"):
        other.replay(f)
    with pytest.raises(ValueError, match="different"):
        b.predict(f)
    g = lib.fit(c, total_mass=5, regularization=1.0, prior=[0, 2, 1, 1, 1])
    h = other.fit(b.constraint("F", target), total_mass=5)
    compared = compare_fits(f, g, h)
    assert compared.mass_l1[0] == 0 and compared.mass_l1[1] > 0 and np.isnan(compared.mass_l1[2])
    assert compared.families == ("unclassified",)
    dist = f.distribution([0, 0.5, 1.5], [-1, 0, 1])
    assert dist.total == pytest.approx(5.0)
    assert dist.mass.sum() + dist.outside + dist.unresolved == pytest.approx(5.0)
    compared.save(tmp_path / "sensitivity.h5")
    read = OrbitComparison.load(tmp_path / "sensitivity.h5")
    np.testing.assert_allclose(read.mass_l1, compared.mass_l1)


@pytest.mark.parametrize("scale", [1.0, 1.0e11, 1.0e-9])
def test_fraction_limits_do_not_vanish_in_physical_units(scale):
    row = OrbitConstraint([[1, 0, 0]], [0.25 * scale], error=0.1 * scale)
    bounds = fraction_bounds([False, True, False], row, total_mass=scale)
    assert bounds.upper == pytest.approx(0.75)
    assert bounds.upper_weights[0] / scale == pytest.approx(0.25)
    wider = fraction_bounds([True, False, False], row, total_mass=scale, tolerance=1.0)
    np.testing.assert_allclose((wider.lower, wider.upper), (0.15, 0.35))
    with pytest.raises(InfeasibleConstraints):
        fraction_bounds(
            [False, True], OrbitConstraint([[0, 0]], [scale], error=0.1 * scale), total_mass=scale, tolerance=0.2
        )


def test_tiny_signed_rows_keep_their_scale_and_hard_rows_are_checked_individually():
    signed = OrbitConstraint([[1.0e-20, -1.0e-20]], [2.0e-20])
    np.testing.assert_allclose(fit_weights(signed, solver="projected", total_mass=4.0).weights, [3.0, 1.0])
    np.testing.assert_allclose(fit_weights(signed, solver="nnls").weights, [2.0, 0.0])
    with pytest.raises(InfeasibleConstraints, match="eligible"):
        fit_weights(OrbitConstraint([[1]], [1], valid=np.array([False])), total_mass=1)
    with pytest.raises(RuntimeError, match="violating"):
        fit_weights(
            OrbitConstraint(np.eye(2), [1.0e15, 1.0], hard=True),
            solver=lambda problem: [1.0e15, 0.0],
            solver_id="violates-second-row",
        )


def test_custom_constraint_units_and_residual_indices():
    from pynbody.units import UnitsException

    scaled = OrbitConstraint(
        SimArray([[2.0]], "1e2"), SimArray([2.0], "1e5 Msol"), covariance=SimArray([[1.0]], "1e4 Msol^2"), unit="Msol"
    )
    assert scaled.covariance[0, 0] == pytest.approx(1.0e4)
    np.testing.assert_allclose(fit_weights(scaled).weights, [1000.0])
    with pytest.raises(UnitsException):
        OrbitConstraint([[1.0]], SimArray([2.0], "km"), unit="Msol")
    with pytest.raises(ValueError, match="map shape"):
        OrbitConstraint([[1.0]], [2.0], map_shape=(1,), index=np.array([2]))


@pytest.mark.parametrize("scale", [1.0, 1.0e11])
def test_faint_orbit_in_hard_light_total_does_not_set_optimizer_tolerance(scale):
    # A very high M/L in the first column permits a feasibility vertex
    # millions of times more massive than the well-determined solution.
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 4))
    actual = rng.uniform(0.5, 1.0, 4) * scale
    light = np.array([[1.0e-7, 1.0, 1.0, 1.0]])
    hard = OrbitConstraint(light, light @ actual, hard=True, name="luminosity")
    soft = OrbitConstraint(a, a @ actual, error=scale)
    solved = fit_weights(hard, soft, solver="slsqp")
    np.testing.assert_allclose(solved.weights / scale, actual / scale, atol=2e-6)
    assert solved.chi2 < 1e-10


@pytest.mark.parametrize("method", ["projected", "slsqp"])
@pytest.mark.parametrize("mass", [1.0, 1.0e10])
def test_precise_total_cannot_silence_a_weaker_aperture(method, mass):
    # The independently measured total has no leverage on how to split it.
    # Gradient steps in the one admissible direction must still fit the aperture.
    target = OrbitConstraint([[1, 1], [1, 0]], [mass, 0.1 * mass], error=[1e-7 * mass, mass])
    fit = fit_weights(target, total_mass=mass, solver=method)
    np.testing.assert_allclose(fit.weights / mass, [0.1, 0.9], atol=2e-7)
    assert fit.chi2 < 1.0e-12


@pytest.mark.parametrize("method", ["projected", "slsqp"])
def test_well_measured_cell_leaves_two_orbits_free(method):
    # One accurate cell already fits at the initial uniform mixture. A small
    # step due to its large curvature does not establish stationarity.
    target = OrbitConstraint([[1, 0, 0], [0, 1, 0]], [1 / 3, 0.1], error=[1e-6, 1.0])
    fit = fit_weights(target, total_mass=1, solver=method)
    np.testing.assert_allclose(fit.weights, [1 / 3, 0.1, 2 / 3 - 0.1], atol=2e-7)
    assert fit.chi2 < 1.0e-12


@pytest.mark.parametrize("implicit", [False, True])
@pytest.mark.parametrize("n", [4, 1024])
def test_first_order_check_follows_an_active_bound(implicit, n, tmp_path):
    # The tight row measures total light. The remaining four channels
    # include one negative background-subtracted flux. The optimum puts
    # zero mass in that channel and in every unseen column.
    a = sparse.vstack([sparse.csr_matrix(np.ones((1, n))), sparse.eye(4, n)], format="csr")
    matrix = sparse.linalg.aslinearoperator(a) if implicit else a
    row = OrbitConstraint(
        matrix, [1.0, -0.2, 0.4, 0.3, 0.5], error=[1e-7, 1, 1, 1, 1], source_signature="active-bound-v1"
    )
    fit = fit_weights(row, total_mass=1.0)
    np.testing.assert_allclose(fit.weights[:4], [0, 1 / 3, 0.3 - 0.2 / 3, 0.5 - 0.2 / 3], atol=2e-7)
    assert fit.weights[4:].sum() == pytest.approx(0.0, abs=1e-8)
    assert fit.chi2 == pytest.approx(0.04 * 4 / 3)
    assert fit.solver_check["criterion"] == "simplex_gap"
    fit.save(tmp_path / "active.h5")
    assert WeightFit.load(tmp_path / "active.h5").solver_check == fit.solver_check


def test_overlapping_precise_and_exact_rows_keep_free_dimensions():
    soft = OrbitConstraint([[1, 1, 0], [0, 1, 0]], [0.5, 0.1], error=[1.0e-7, 1])
    fixed = OrbitConstraint([[1, 1, 0]], [0.5], hard=True, name="inner")
    fit = fit_weights(fixed, soft, total_mass=1.0)
    np.testing.assert_allclose(fit.weights, [0.4, 0.1, 0.5], atol=2e-7)
    assert fit.chi2 < 1.0e-12
