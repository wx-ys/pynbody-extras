"""Full-search calibration, held-out controls and failure denominators."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binomtest, norm

from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.photometry import Injection, bootstrap, calibrate, compare, recover


def detector(flux=0.0):
    return ImageData(np.array([[100.0, flux, 0.0, 0.0, 0.0]]))


def hypotheses():
    models = {
        "null": {"host": {"profile": "point"}},
        "b": {"host": {"profile": "point"}, "bar": {"profile": "point"}},
        "r": {"host": {"profile": "point"}, "ring": {"profile": "point"}},
    }
    fixed = {"host.x0": 0.5, "host.y0": 0.5}
    options = {
        "b": {"fixed": {**fixed, "bar.x0": 1.5, "bar.y0": 0.5}},
        "r": {"fixed": {**fixed, "ring.x0": 2.5, "ring.y0": 0.5}},
    }
    return models, {"variance": 1.0, "fixed": fixed, "options": options}


def test_search_rank_calibration_matches_independent_control_order_and_ties():
    models, settings = hypotheses()
    # Realized controls are used exactly once. The second candidate wins half
    # the training draws, so fixing the winner of the observed fit is wrong.
    controls = [detector(f) for f in [0, 2, 0, 1, 0, 4, 0, 3, 0, 8, 1, 6, 7]]
    for im, r in zip(controls[::2], [1, 6, 2, 7, 5, 2, 3], strict=True):
        im.data[0, 2] = r
    injected = [detector(f) for f in [8, 7, 9, 10]]
    report = calibrate(
        detector(6.5), models, null=controls, alternative=injected, train=9, draws=4, alpha=0.2, **settings
    )
    assert report.threshold == pytest.approx(36)
    assert report.decision == "detected" and report.observed.winner == "b"
    assert report.p_bounds == pytest.approx((0.2, 0.2))
    assert -compare(report.fits["null"], report.fits["b"])["delta_score"] == pytest.approx(6.5**2)
    assert report.fpr.total == 4 and report.fpr.detected == 2 and report.fpr.inconclusive == 0
    assert report.completeness.rate == 1.0
    assert report.fpr.ci == pytest.approx(tuple(binomtest(2, 4).proportion_ci()))
    assert [r.status for r in report.null.draws] == ["detected", "not_detected", "not_detected", "detected"]
    assert report.false_negative_rate.rate == 0.0
    summary = report.to_dict()
    assert summary["fpr"] == summary["null"]["detections"]
    assert summary["completeness"]["total"] == summary["false_negative_rate"]["total"] == 4
    assert summary["reference"] == "null" and summary["statistic"] == "score"
    assert summary["training_failures"] == 0 and summary["alternative_source"] == "controls"
    assert report.to_dict()["null"]["draws"][2]["status"] == "not_detected"


def host_search():
    models, _ = hypotheses()
    candidates, options = {}, {}
    for label, x in (("left", 0.5), ("right", 1.5)):
        fixed = {"host.x0": x, "host.y0": 0.5}
        candidates[label] = models["null"]
        candidates[label + "_ring"] = models["r"]
        options[label] = {"fixed": fixed}
        options[label + "_ring"] = {"fixed": {**fixed, "ring.x0": 2.5, "ring.y0": 0.5}}
    return candidates, {"variance": 1.0, "reference": ("right", "left"), "options": options}


@pytest.mark.parametrize("statistic,penalty", [("score", 0), ("bic", np.log(5)), (lambda a, b: a.score - b.score, 0)])
def test_hosts_are_reselected_on_both_sides_of_each_search(statistic, penalty):
    models, settings = host_search()

    def image(i):
        host = (8.0, 2.0) if i % 2 else (1.0, 10.0)
        return ImageData(np.array([[*host, float(i), 0.0, 0.0]]))

    controls = [image(i) for i in range(6)]
    injected = [image(6), image(7)]
    report = calibrate(
        image(5),
        models,
        null=controls,
        alternative=injected,
        statistic=statistic,
        train=4,
        draws=2,
        alpha=0.2,
        **settings,
    )
    # After fitting the best of the two hosts, only the third pixel contributes.
    assert report.threshold == pytest.approx(9 - penalty)
    assert report.observed.reference == "left" and report.decision == "detected"
    for i, draw in enumerate(report.training + report.null.draws + report.alternative.draws):
        assert draw.reference == ("left" if i % 2 else "right")
        assert draw.winner == draw.reference + "_ring"
        assert draw.statistic == pytest.approx(i**2 - penalty)
        assert set(draw.failed_starts) == set(models)
    assert report.to_dict()["training"][0]["reference"] == "right"


def test_fitted_host_and_failed_reference_group():
    models, settings = host_search()
    seen = []

    def noise(mean, rng):
        seen.append(mean.data.copy())
        return mean

    kwargs = dict(settings, train=4, draws=2, alpha=0.2, noise=noise)
    # Equal scores break ties by label, even with reverse input order.
    tied = calibrate(detector(100), models, **kwargs)
    assert tied.observed.reference == "left"
    seen.clear()
    report = calibrate(detector(130), models, **kwargs)
    assert report.observed.reference == "right" and len(seen) == 6
    for mean in seen:
        np.testing.assert_allclose(mean, report.fits["right"].model.data)
    seen.clear()

    def reject_left(f):
        return "ring.flux" in f.params or f.fixed["host.x0"] != 0.5

    # Rejecting the worse null must also disable its group's plug-in.
    failed = calibrate(detector(130), models, accept=reject_left, **kwargs)
    assert failed.observed.failed == ("left",)
    assert failed.observed.reference is None and failed.null_source == "unavailable"
    assert failed.decision == "inconclusive" and not seen
    external = calibrate(detector(130), models, null=detector(), accept=reject_left, **kwargs)
    assert external.training_failures == 4 and external.fpr.inconclusive == 2
    assert all(set(draw.flags) == set(models) for draw in external.training)


def test_failure_uncertainty_and_unresolved_training_thresholds():
    models, settings = hypotheses()
    controls = [detector(f) for f in [-1, 1, 2, 3, 4, 5, 6, 7, 8, -1, 7.5, 9, 5]]

    # Reject one whole comparison, even though the other alternative converged.
    def accept(fit):
        return not ("ring.flux" in fit.params and fit.residual.data[0, 1] < 0)

    report = calibrate(detector(7.5), models, null=controls, train=9, draws=4, alpha=0.2, accept=accept, **settings)
    assert report.threshold_bounds == pytest.approx((49, 64))
    assert report.p_bounds == pytest.approx((0.2, 0.3))
    assert report.decision == "inconclusive" and report.training[0].failed == ("r",)
    assert report.null.draws[0].failed == ("r",)
    assert report.fpr.detected == 1 and report.fpr.not_detected == 1 and report.fpr.inconclusive == 2
    assert report.fpr.rate == 0.5 and report.fpr.bounds == (0.25, 0.75)
    assert report.fpr.ci[0] == pytest.approx(binomtest(1, 4).proportion_ci().low)
    assert report.fpr.ci[1] == pytest.approx(binomtest(3, 4).proportion_ci().high)
    low = calibrate(detector(99.0), models, null=controls[:4], train=3, draws=1, alpha=0.1, **settings)
    assert low.threshold is None and low.decision == "inconclusive"
    assert low.fpr.rate is None and low.fpr.bounds == (0.0, 1.0)


def test_numerical_curvature_failure_keeps_scores_and_conservative_coverage(monkeypatch):
    from pynbodyext.imaging.photometry import _diagnostics

    def unavailable(*args):
        raise np.linalg.LinAlgError("no numerical curvature")

    monkeypatch.setattr(_diagnostics, "_jacobian", unavailable)
    models, settings = hypotheses()
    controls = [detector(f) for f in range(7)]
    truth = {"bar.flux": 10.0}
    args = {"null": controls, "alternative": Injection(detector(10), truth), "train": 4, "draws": 3, "alpha": 0.2}
    report = calibrate(detector(10), models, **args, **settings)
    assert report.decision == "detected"
    assert "uncertainty_unavailable" in report.fits["b"].flags
    assert np.isnan(report.fits["b"].stderr["bar.flux"])
    assert report.alternative.parameters["b"]["bar.flux"].coverage.inconclusive == 3
    strict = calibrate(
        detector(10), models, accept=lambda f: "uncertainty_unavailable" not in f.flags, **args, **settings
    )
    assert strict.decision == "inconclusive" and strict.training_failures == 4
    assert strict.fpr.inconclusive == strict.completeness.inconclusive == 3


def test_reproducible_independent_streams_and_paired_full_recipe():
    models, settings = hypotheses()
    seen = []

    def sampled(im, rng):
        value = rng.normal(size=im.shape)
        seen.append(value.tobytes())
        return im.with_data(im.data + value)

    def statistic(a, b):
        assert a.fingerprint == b.fingerprint
        assert len(a.trials) == 2 and len(b.trials) == 3
        return -compare(a, b)["delta_bic"]

    for item in settings["options"].values():
        item["starts"] = 3
    args = dict(
        alternative=Injection(detector(4), {"bar.flux": 4.0}),
        seed=7,
        train=16,
        draws=10,
        alpha=0.2,
        fit_seed=3,
        noise=sampled,
        starts=2,
        statistic=statistic,
        **settings,
    )
    first = calibrate(detector(4), models, **args)
    assert first.null_source == "plug_in" and len(set(seen)) == 36
    assert first.alternative.parameters["b"]["bar.flux"].n == 10
    second = calibrate(detector(4), models, **args, workers=2)
    assert first.training == second.training and first.alternative == second.alternative
    assert sorted(seen[:36]) == sorted(seen[36:])
    again = calibrate(detector(4), models, **{**args, "train": 19})
    assert [d.statistic for d in again.null.draws] == [d.statistic for d in first.null.draws]


def test_failed_fit_and_unavailable_aicc_are_never_treated_as_absence():
    models, settings = hypotheses()
    models["bad"] = "point"

    def failed(residual, x0, **kwargs):
        return SimpleNamespace(x=x0, success=False, message="budget exhausted", nfev=1)

    settings["options"]["bad"] = {"fixed": {}, "max_nfev": 1, "backend": failed}
    report = calibrate(detector(8), models, train=4, draws=3, alpha=0.2, **settings)
    assert report.decision == "inconclusive"
    assert all("bad" in draw.failed for draw in report.null.draws)
    assert report.fpr.inconclusive == 3 and report.fpr.ci == (0, 1)
    models, settings = hypotheses()
    report = calibrate(
        detector(8),
        models,
        train=4,
        draws=3,
        alpha=0.2,
        mask=np.array([[1, 1, 1, 0, 0]], bool),
        statistic="aicc",
        **settings,
    )
    assert report.decision == "inconclusive" and report.threshold is None


def test_bias_and_interval_coverage_do_not_condition_on_detection():
    models, settings = hypotheses()
    controls = [detector(i) for i in range(1, 14)]
    sims = [Injection(detector(i), {"bar.flux": 5}) for i in [3, 4.1, 5.2, 7.5]]
    report = calibrate(
        detector(8), models, null=controls, alternative=sims, train=9, draws=4, level=0.68, alpha=0.2, **settings
    )
    parameter = report.alternative.parameters["b"]["bar.flux"]
    assert parameter.n == 4 and parameter.bias == pytest.approx(-0.05)
    assert parameter.coverage.rate == 0.5
    assert report.completeness.detected == 0


def test_full_bootstrap_retains_failures_and_refits_original_model():
    calls = []

    def solver(residual, x0, **kwargs):
        calls.append(x0.copy())
        return SimpleNamespace(x=x0, success=len(calls) not in (5, 6), nfev=1, message="test")

    # A direct optimizer is invoked for both starts on every image.
    result = bootstrap(
        detector(0),
        "point",
        fixed={"point.x0": 0.5, "point.y0": 0.5},
        backend=solver,
        variance=1.0,
        starts=2,
        draws=20,
        level=0.95,
        seed=3,
    )
    assert len(calls) == 42
    interval = result.intervals["point.flux"]
    assert interval.total == 20 and interval.n == 19
    assert interval.envelope == (-np.inf, np.inf)
    assert result.failed == (1,)
    assert result.fit.start_scatter["point.flux"] != pytest.approx(interval.stderr)


def test_coincident_components_do_not_give_precise_bootstrap_or_injection_ratios():
    models, settings = hypotheses()
    # Both fluxes are nonnegative. Identical response columns let the linear
    # solver make an arbitrary split even on high-S/N detections.
    fixed = {"host.x0": 0.5, "host.y0": 0.5, "bar.x0": 0.5, "bar.y0": 0.5}
    model = models.pop("b")
    refits = bootstrap(detector(), model, fixed=fixed, variance=1, draws=6)
    assert refits.fit.success and "bar.flux" in refits.fit.unidentified
    for key in ("bar.flux", "Bar/T", "aperture.Bar/T"):
        interval = refits.intervals[key]
        assert interval.total == 6 and interval.n == 0
        assert interval.interval is None and interval.contains(0.5) is None

    report = calibrate(
        detector(),
        {"null": models["null"], "pair": model},
        fixed=settings["fixed"],
        options={"pair": {"fixed": fixed}},
        variance=1,
        alternative=Injection(detector(), {"Bar/T": 0.5}),
        null=detector(),
        alpha=0.2,
        train=4,
        draws=3,
    )
    recovered = report.alternative.parameters["pair"]["Bar/T"]
    assert recovered.n == 0 and recovered.bias is None and recovered.coverage.inconclusive == 3
    tied = bootstrap(detector(), model, fixed=fixed, variance=1, ties={"bar.flux": "host.flux"}, draws=6)
    assert tied.intervals["Bar/T"].interval == pytest.approx((0.5, 0.5))


def test_bootstrap_linear_case_matches_analytic_errors_and_original_nan_mask():
    image = detector()
    image.data[0, 3] = np.nan
    result = bootstrap(
        image, "point", fixed={"point.x0": 0.5, "point.y0": 0.5}, variance=4, draws=400, seed=45, level=0.9
    )
    interval = result.intervals["point.flux"]
    assert interval.n == interval.total == 400
    assert interval.interval == pytest.approx(100 + 2 * norm.ppf([0.05, 0.95]), abs=0.6)
    assert interval.interval == interval.envelope
    assert interval.stderr == pytest.approx(2, abs=0.22)
    assert result.fit.n_pixels == 4
    assert result.fit.trials[0]["params"]["point.flux"] == pytest.approx(100)


@pytest.mark.parametrize(
    "overrides",
    [
        {"alpha": 1},
        {"alpha": 0},
        {"level": np.nan},
        {"confidence": -0.2},
        {"train": 0},
        {"draws": True},
        {"workers": 0},
        {"reference": "missing"},
        {"reference": ()},
        {"reference": ("null", "missing")},
        {"reference": ("null", "null")},
        {"reference": ("null", "b", "r")},
        {"reference": ["null", 1]},
        {"reference": 1},
        {"statistic": "unknown"},
        {"options": {"bad": {}}},
        {"options": {"null": {"variance": 9.0}}},
        {"null": [detector()]},
    ],
)
def test_bad_calibration_is_rejected(overrides):
    models, settings = hypotheses()
    with pytest.raises(ValueError):
        calibrate(detector(), models, **{**settings, "train": 2, "draws": 1, **overrides})


def test_shifted_heldout_population_never_changes_training_or_observed_statistic():
    models, settings = hypotheses()
    clean = [detector(i) for i in range(13)]
    baseline = calibrate(detector(3), models, null=clean, train=9, draws=4, alpha=0.2, **settings)
    shifted = calibrate(
        detector(3), models, null=clean[:9], validation_null=[detector()] * 4, train=9, draws=4, alpha=0.2, **settings
    )
    assert baseline.observed == shifted.observed
    assert baseline.threshold == shifted.threshold
    assert baseline.fpr.detected == 4 and shifted.fpr.not_detected == 4
    with pytest.raises(ValueError, match="distinct"):
        calibrate(detector(3), models, null=clean, validation_null=clean, train=9, draws=4, alpha=0.2, **settings)


@pytest.mark.parametrize("alias", ["observed", "split", "validation", "alternative"])
def test_realized_training_images_cannot_leak_across_external_splits(alias):
    models, settings = hypotheses()
    controls = [detector(i) for i in range(6)]
    sample = controls[1]
    observed = sample if alias == "observed" else detector(9)
    options = {"null": controls}
    if alias == "split":
        controls[-1] = sample
    elif alias == "validation":
        options["validation_null"] = controls[1:3]
    elif alias == "alternative":
        options["alternative"] = [Injection(sample, {}), detector()]
    with pytest.raises(ValueError, match="distinct"):
        calibrate(observed, models, train=4, draws=2, alpha=0.2, **settings, **options)


def test_external_images_are_read_only_once_and_in_their_assigned_stream():
    from collections import Counter

    class Controls(list):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    reads = []
    models, settings = hypotheses()
    controls = Controls(detector(i) for i in range(8))
    calibrate(detector(3), models, null=controls, train=4, draws=3, alpha=0.2, workers=2, **settings)
    assert Counter(reads[:4]) == Counter(range(4))
    assert Counter(reads[4:]) == Counter(range(4, 7))


def test_control_split_checks_band_identity_and_allows_independent_noise_on_the_same_mean():
    models, settings = hypotheses()
    shared = detector(1)
    controls = [{"g": detector(i), "r": detector(i + 1)} for i in range(6)]
    controls[3]["r"] = shared
    controls[5]["r"] = shared
    with pytest.raises(ValueError, match="distinct"):
        calibrate({"g": detector(1), "r": detector(2)}, models, null=controls, train=4, draws=2, **settings)
    result = calibrate(shared, models, null=shared, alternative=shared, train=4, draws=2, alpha=0.2, **settings)
    assert result.null_source == "expectation" and result.fpr.total == 2


def test_real_solver_budget_is_replayed_and_empirical_unknowns_are_counted():
    models, settings = hypotheses()
    models["short"] = "point"
    settings["options"]["short"] = {"fixed": {}, "max_nfev": 1}
    report = calibrate(detector(8), models, train=4, draws=4, alpha=0.2, **settings)
    for draw in (*report.training, *report.null.draws):
        assert draw.failed_starts["short"] == int("short" in draw.failed)
        if "short" in draw.failed:
            assert draw.statistic is None
            assert "not_converged" in draw.flags["short"]
    assert report.fpr.total == 4 and report.training
    assert report.fpr.inconclusive == sum(d.status == "inconclusive" for d in report.null.draws)


def test_rejected_reference_has_no_plugin_and_allows_external_controls():
    models, settings = hypotheses()

    def reject(fit):
        return len(fit.params) > 3

    report = calibrate(detector(), models, accept=reject, train=4, draws=3, alpha=0.2, **settings)
    assert report.null_source == "unavailable" and report.decision == "inconclusive"
    assert report.fpr.total == 0 and report.fpr.ci == (0.0, 1.0)
    assert report.threshold is None and report.p_bounds is None
    external = calibrate(detector(), models, accept=reject, null=detector(), train=4, draws=3, alpha=0.2, **settings)
    assert external.fpr.inconclusive == 3 and external.fpr.total == 3 and external.threshold is None
    assert all(d.failed == ("null",) for d in external.training)


def test_poisson_and_named_band_injections_refit_all_models():
    models, settings = hypotheses()
    call_count = 0

    def recipe(rng):
        nonlocal call_count
        call_count += 1
        flux = float(rng.uniform(4.0, 6.0))
        return Injection({"b": detector(2 * flux), "r": detector(flux)}, {"bar.flux@r": flux, "bar.flux@b": 2 * flux})

    settings.pop("variance")
    control = {"b": detector(), "r": detector()}
    report = calibrate(
        control, models, objective="poisson", null=control, alternative=recipe, train=9, draws=6, alpha=0.2, **settings
    )
    assert call_count == 6
    assert report.alternative.parameters["b"]["bar.flux@r"].total == 6
    assert report.null_source == "expectation" and report.completeness.total == 6
    assert report.fits["b"].backend == "joint"


def test_calibration_checks_callback_units_shapes_and_truth_keys():
    models, settings = hypotheses()
    with pytest.raises(ValueError, match="truth"):
        calibrate(
            detector(),
            models,
            train=4,
            draws=1,
            alpha=0.2,
            alternative=Injection(detector(), {"absent": 0.0}),
            **settings,
        )
    with pytest.raises(ValueError, match="shape"):
        next(recover(detector(), models, noise=lambda im, rng: ImageData(np.zeros((5, 1))), **settings))
    # A physically identical footprint in different units would otherwise
    # silently rescale numeric centres, bounds and starting values.
    ref = ImageData(detector().data, extent=(0.0, 5.0, 0.0, 1.0), x_units="kpc", y_units="kpc")
    other = ImageData(detector().data, extent=(0.0, 5000.0, 0.0, 1000.0), x_units="pc", y_units="pc")
    with pytest.raises(ValueError, match="geometry units"):
        next(recover(ref, models, noise=lambda im, rng: other, **settings))
    with pytest.raises(ValueError, match="units"):
        next(recover(detector(), models, noise=lambda im, rng: im.with_data(im.data, units="Msol"), **settings))
    with pytest.raises(ValueError, match="valid pixels"):
        next(recover(detector(), models, noise=lambda im, rng: detector(np.nan), **settings))


def test_rank_rule_exhaustive_failure_assignments_and_ties():
    from itertools import product

    from pynbodyext.imaging.photometry._statistics import Threshold

    for alpha in (0.1, 0.3, 0.5, 0.9):
        for missing in (0, 1, 3, 6):
            known = list(range(9 - missing))
            threshold = Threshold(known + [None] * missing, alpha, 0.95)
            for observed in (-1.0, 1.0, 2.0, 3.5, 6.0, 10.0):
                verdicts = set()
                for fill in product((-9.0, 12.0), repeat=missing):
                    p = (1 + sum(t >= observed for t in [*known, *fill])) / 10
                    verdicts.add("detected" if p <= alpha else "not_detected")
                assert threshold.decide(observed) == (verdicts.pop() if len(verdicts) == 1 else "inconclusive")


def test_numerically_tied_boundary_fit_uses_no_score_gain():
    from dataclasses import replace

    from pynbodyext.imaging.photometry._calibration import _gain

    models, settings = hypotheses()
    r = calibrate(detector(-1), models, null=detector(), train=9, draws=1, alpha=0.2, **settings)
    fitted = r.fits["null"]
    # An inactive nonnegative term can change floating-point summation order.
    less = replace(r.fits["b"], score=np.nextafter(fitted.score, 0.0))
    assert compare(fitted, less)["delta_score"] < 0
    assert _gain(fitted, less, "score") == 0.0
    assert _gain(fitted, less, "aic") == -2.0
    assert _gain(fitted, less, lambda a, b: a.score - b.score) > 0
    # No absolute floor on a scale-dependent residual.
    tiny = replace(fitted, score=2.0e-31)
    assert _gain(tiny, replace(less, score=1.0e-31), "score") == 1.0e-31


def test_numerical_solver_failure_keeps_retry_and_uncertainty_denominators():
    from scipy.optimize import least_squares

    from pynbodyext.imaging.photometry import fit

    calls = []

    def fail_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("failed test factorization")
        return least_squares(*args, **kwargs)

    fixed = {"point.x0": 0.5, "point.y0": 0.5}
    result = fit(detector(), "point", fixed=fixed, backend=fail_first, starts=2, variance=1.0)
    assert result.success and result.best == 1 and len(calls) == 2
    assert not result.trials[0]["success"] and "factorization" in result.trials[0]["message"]
    assert "failed_start" in result.flags

    def fail_negative(residual, x0, **kwargs):
        if residual(x0)[1] > 0:
            raise np.linalg.LinAlgError("negative control")
        return least_squares(residual, x0, **kwargs)

    models, options = hypotheses()
    controls = [detector(i) for i in (1, 2, 3, 4, 5, -2)]
    options["options"]["null"] = {"backend": fail_negative}
    report = calibrate(detector(7), models, null=controls, train=4, draws=2, alpha=0.2, **options)
    assert report.fpr.total == 2 and report.fpr.inconclusive == 1
    assert report.null.draws[-1].failed_starts["null"] == 1
    assert "not_converged" in report.null.draws[-1].flags["null"]
    boot = bootstrap(detector(), "point", fixed=fixed, backend=fail_negative, variance=1.0, seed=17, draws=15)
    count = boot.intervals["point.flux"]
    assert 0 < len(boot.failed) < 15
    assert count.total == 15 and count.n + len(boot.failed) == 15
    assert count.envelope == (-np.inf, np.inf)


@pytest.mark.parametrize("n_missing", [0, 1, 2, 4, 5, 6])
@pytest.mark.parametrize("tied", [False, True])
def test_bootstrap_coverage_brackets_every_missing_order_assignment(n_missing, tied):
    from itertools import product

    from pynbodyext.imaging.photometry._bootstrap import _interval

    good = [1.0] * (6 - n_missing) if tied else list(map(float, range(6 - n_missing)))
    measured = _interval(good, 1.0, 6, 0.5)
    for truth in (-10.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 11.0):
        hits = set()
        for missing in product((-20.0, truth, 20.0), repeat=n_missing):
            values = sorted(good + list(missing))
            hits.add(values[1] <= truth <= values[4])
        assert measured.contains(truth) is (next(iter(hits)) if len(hits) == 1 else None)
    with pytest.raises(ValueError, match="finite"):
        measured.contains(np.nan)


def test_one_custom_residual_is_shared_only_inside_an_explicit_search_statistic():
    models, options = hypotheses()
    states = []

    def objective(prediction, data):
        return np.arcsinh(prediction) - np.arcsinh(data)

    def statistic(ref, candidate):
        assert ref.objective == candidate.objective == "custom"
        assert ref.fingerprint == candidate.fingerprint
        states.append((ref.score, candidate.score))
        return ref.score - candidate.score

    opts = {
        **options,
        "objective": objective,
        "null": detector(),
        "train": 4,
        "draws": 2,
        "alpha": 0.2,
        "noise": lambda mean, rng: mean.with_data(mean.data + rng.normal(size=mean.shape)),
    }
    opts.pop("variance")
    r = calibrate(detector(3), models, statistic=statistic, **opts)
    assert r.statistic == "custom" and len(states) == 2 * (1 + 4 + 2)
    assert r.fpr.total == 2
    with pytest.raises(ValueError, match="built-in"):
        compare(r.fits["null"], r.fits["b"])
    with pytest.raises(ValueError, match="statistic"):
        calibrate(detector(3), models, **opts)


def test_preset_scan_failures_are_counted_and_all_other_searches_run(monkeypatch):
    from pynbodyext.imaging.photometry import _solve, render

    observed = render(ImageData(np.zeros((11, 11))), {"disk": {"profile": "exponential", "flux": 100.0, "h": 2.0}})
    calls = []

    def broken_scan(*_):
        calls.append(1)
        raise np.linalg.LinAlgError("scan failure")

    monkeypatch.setattr(_solve, "_seed_bar", broken_scan)
    result = calibrate(
        observed,
        {"null": "disk", "bar": "bulge+disk+bar"},
        null=observed,
        train=4,
        draws=1,
        alpha=0.2,
        max_nfev=1,
        variance=0.01,
    )
    assert len(calls) == 6
    assert result.training_failures == 4 and result.fpr.inconclusive == 1
    assert "scan failure" in result.fits["bar"].trials[0]["message"]
    assert all("bar" in row.failed for row in result.training)
