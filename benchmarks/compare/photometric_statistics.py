"""Test search calibration and bootstrap coverage against known Gaussian laws."""

import argparse
from pathlib import Path

from _comparison import load_source


def check_search(train, draws, seed, workers):
    """Two disjoint nonnegative alternatives against a fitted, disjoint host."""
    import numpy as np
    from scipy.special import ndtr, ndtri

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.photometry import Injection, calibrate

    alpha = 0.05
    signal = 2.5
    host = {"host": {"profile": "point"}}
    fixed = {"host.x0": 0.5, "host.y0": 0.5}
    models = {"null": host}
    options = {}
    for i, name in enumerate(("left", "right"), 1):
        models[name] = host | {name: {"profile": "point"}}
        options[name] = {"fixed": {**fixed, f"{name}.x0": i + 0.5, f"{name}.y0": 0.5}}
    null = ImageData(np.array([[100.0, 0.0, 0.0, 0.0, 0.0]]))
    alternative = ImageData(np.array([[100.0, signal, 0.0, 0.0, 0.0]]))
    result = calibrate(
        alternative,
        models,
        train=train,
        draws=draws,
        seed=seed,
        null=null,
        alternative=Injection(alternative, {"left.flux": signal}),
        variance=1.0,
        fixed=fixed,
        options=options,
        workers=workers,
        alpha=alpha,
    )
    # T=max(0,Z1,Z2)^2 for two independent standard normals under H0.
    target = float(ndtri(np.sqrt(1 - alpha)) ** 2)
    assert result.threshold is not None
    z = np.sqrt(result.threshold)
    print("threshold, population target, quantile CI", result.threshold, target, result.threshold_ci)
    print("FPR using the single-template population threshold", 1 - (1 - alpha) ** 2)
    print("held-out experiment: positive negative inconclusive rate CI expected at fitted threshold")
    for label, rate, exact in (
        ("null", result.fpr, 1 - ndtr(z) ** 2),
        ("injection", result.completeness, 1 - ndtr(z - signal) * ndtr(z)),
    ):
        print(label, rate.detected, rate.not_detected, rate.inconclusive, rate.rate, rate.ci, exact)
        assert rate.inconclusive == 0
        assert abs(rate.rate - exact) < 5 * np.sqrt(exact * (1 - exact) / draws) + 1 / draws
    print("injected amplitude on first site", result.alternative.parameters["left"]["left.flux"], flush=True)


def check_intervals(experiments, draws, seed, workers):
    """Estimate frequentist coverage with an independent bootstrap per observation."""
    import numpy as np
    from scipy.stats import binomtest, norm

    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.photometry import bootstrap, recover

    level = 0.9
    target = 120.0
    sigma = 2.0
    fixed = {"point.x0": 1.5, "point.y0": 0.5}
    mean = ImageData(np.array([[0.0, target, 0.0, 0.0]]))
    hits = missing = 0
    widths = []
    # The simulation and inner conditional fits have disjoint random streams.
    for i, task in enumerate(
        recover(mean, {"fit": "point"}, draws=experiments, seed=seed, variance=sigma**2, fixed=fixed)
    ):
        measured = task["fit"]
        image = mean.with_data(measured.model.data + measured.residual.data)
        inner_seed = int(np.random.SeedSequence(seed, spawn_key=(42, i)).generate_state(1)[0])
        report = bootstrap(
            image, "point", variance=sigma**2, fixed=fixed, seed=inner_seed, draws=draws, workers=workers, level=level
        )
        interval = report.intervals["point.flux"]
        if interval.n < draws:
            missing += 1
        else:
            lo, hi = interval.interval
            hits += int(lo <= target <= hi)
            widths.append(hi - lo)
    expected_width = 2 * sigma * norm.ppf((1 + level) / 2)
    print("bootstrap coverage: hits total unresolved CI, median width, Gaussian width")
    print(
        hits,
        experiments,
        missing,
        tuple(binomtest(hits, experiments).proportion_ci()),
        np.median(widths),
        expected_width,
    )
    assert not missing
    # Exact expected coverage for the two empirical order statistics of a symmetric location family.
    rank_tail = int(np.floor(draws * (1 - level) / 2 + 1e-12))
    expected = (draws - 2 * rank_tail - 1) / (draws + 1)
    print("finite simulation coverage target", expected, flush=True)
    assert abs(hits / experiments - expected) < 5 * np.sqrt(expected * (1 - expected) / experiments) + 1 / experiments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--train", type=int, default=999)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--experiments", type=int, default=128)
    parser.add_argument("--inner", type=int, default=199)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=71053)
    args = parser.parse_args()
    if min(args.train, args.inner) < 19 or args.draws < 1 or args.experiments < 0:
        parser.error("Use at least 19 training and inner draws, positive test draws and nonnegative experiments.")
    load_source(args.source, (), threads=1)
    check_search(args.train, args.draws, args.seed, args.workers)
    if args.experiments:
        check_intervals(args.experiments, args.inner, args.seed + 1, args.workers)


if __name__ == "__main__":
    main()
