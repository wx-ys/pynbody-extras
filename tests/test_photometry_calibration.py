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
    return models, dict(variance=1.0, fixed=fixed, options=options)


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
    assert report.to_dict()["null"]["draws"][2]["status"] == "not_detected"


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
