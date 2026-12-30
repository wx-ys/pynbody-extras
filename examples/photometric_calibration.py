"""Calibrate a two-angle bar search and check conditional flux intervals."""

import argparse
from pathlib import Path

import numpy as np

from pynbodyext.imaging.image import ImageData, gaussian_psf
from pynbodyext.imaging.photometry import Injection, bootstrap, calibrate, compare, render


def scene():
    grid = ImageData(np.zeros((23, 23)), extent=(-11.5, 11.5, -11.5, 11.5), x_units="kpc", y_units="kpc")
    disk = {"profile": "exponential", "h": 3.1, "q": 0.62, "pa": 20.0, "flux": 1550.0}
    bar = {"profile": "ferrers", "a": 5.3, "q": 0.33, "pa": 72.0, "alpha": 1.5, "flux": 42.0}
    psf = gaussian_psf(fwhm=2.0)
    settings = {"psf": psf, "background": 2.5}
    null = render(grid, {"disk": disk}, order=8, **settings)
    injection = render(grid, {"disk": disk, "bar": bar}, order=8, **settings)
    # A fixed, periodic Gaussian field in squared detector units.
    c = np.cos(2 * np.pi * np.fft.fftfreq(23))
    power = 0.85**2 * (1 + 0.35 * c[:, None] + 0.2 * c)
    white = np.random.default_rng(7).standard_normal(grid.shape)
    observed = injection.with_data(injection.data + np.fft.ifft2(np.sqrt(power) * np.fft.fft2(white)).real)
    valid = np.ones(grid.shape, bool)
    valid[3:6, 4:7] = False
    settings.update(mask=valid, noise_power=power)
    truth = {"bar.flux": bar["flux"], "Bar/T": bar["flux"] / (bar["flux"] + disk["flux"])}
    return observed, null, Injection(injection, truth), settings


def search():
    # Keep this small example linear. Each of the two search positions
    # is fitted on every control, even if it loses on the measured image.
    disk = {"disk": {"profile": "exponential"}}
    models = {"null": disk}
    host = {"disk.x0": 0.0, "disk.y0": 0.0, "disk.h": 3.1, "disk.q": 0.62, "disk.pa": 20.0}
    options = {"null": {"fixed": host}}
    for angle in (25, 72):
        label = f"bar{angle}"
        models[label] = {**disk, "bar": {"profile": "ferrers"}}
        options[label] = {
            "fixed": {
                **host,
                "bar.x0": 0.0,
                "bar.y0": 0.0,
                "bar.pa": angle,
                "bar.a": 5.3,
                "bar.q": 0.33,
                "bar.alpha": 1.5,
            }
        }
    return models, options


def counts(label, rate):
    print(
        label,
        "yes/no/unresolved",
        rate.detected,
        rate.not_detected,
        rate.inconclusive,
        "fraction among decisions",
        rate.rate,
        "all-draw range",
        rate.bounds,
        "95% CI",
        rate.ci,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=39)
    parser.add_argument("--draws", type=int, default=24)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    observed, control, alternative, settings = scene()
    models, options = search()
    report = calibrate(
        observed,
        models,
        null=control,
        alternative=alternative,
        options=options,
        train=args.train,
        draws=args.draws,
        seed=683,
        alpha=0.10,
        level=0.90,
        workers=args.workers,
        **settings,
    )
    for name in ("bar25", "bar72"):
        delta = compare(report.fits["null"], report.fits[name])
        print(name, "candidate minus null", delta["delta_score"])
    print(report.decision, "best angle model", report.observed.winner, "rank bounds", report.p_bounds)
    print(
        "training failures",
        report.training_failures,
        "of",
        len(report.training),
        "threshold bounds",
        report.threshold_bounds,
        "quantile CI",
        report.threshold_ci,
    )
    counts("false positives", report.fpr)
    counts("completeness", report.completeness)
    counts("misses", report.false_negative_rate)
    print(
        "detections assigned to the injected angle",
        sum(d.winner == "bar72" and d.status == "detected" for d in report.alternative.draws),
    )
    recovery = report.alternative.parameters["bar72"]["bar.flux"]
    print("bar flux bias", recovery.bias, "estimable", recovery.n, "of", recovery.total)
    counts("90% local error coverage", recovery.coverage)
    # This model was specified in advance. The interval conditions on it.
    refits = bootstrap(
        observed, models["bar72"], draws=99, level=0.90, seed=742, workers=args.workers, **options["bar72"], **settings
    )
    print("conditional bar fraction", refits.intervals["Bar/T"])
    assert report.fpr.total == report.completeness.total == args.draws
    assert report.fits["null"].band.noise["probe_error"] < 1.0e-10
    if args.figure:
        figure(observed, report, args.figure)


def figure(observed, report, path):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 6.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1.2, 1))
    ref = report.fits["null"]
    best = report.fits[report.observed.winner or "bar72"]
    observed = observed.with_data(np.where(ref.band.valid, observed.data, np.nan))
    for i, (image, title) in enumerate(
        ((observed, "Measured image"), (ref.residual, "Disk residual"), (best.residual, "Disk and bar residual"))
    ):
        ax = fig.add_subplot(grid[0, i])
        limits = {"cmap": "magma"} if i == 0 else {"cmap": "RdBu_r", "vmin": -3.5, "vmax": 3.5}
        artist = image.display.draw(ax=ax, aspect="equal", **limits)
        fig.colorbar(artist, ax=ax, shrink=0.82, pad=0.025)
        ax.set_title(title)
        ax.set_xlabel("x [kpc]")
        ax.set_ylabel("y [kpc]" if i == 0 else "")
        ax.tick_params(labelleft=i == 0)
    ax = fig.add_subplot(grid[1, :])
    for draws, label, colour in [
        (report.training, "Training controls", "#6A7481"),
        (report.null.draws, "Held-out controls", "#2355A2"),
        (report.alternative.draws, "Bar injections", "#BA4B26"),
    ]:
        scores = np.sort([r.statistic for r in draws if r.statistic is not None])
        if scores.size:
            ax.step(
                scores,
                1 - np.arange(len(scores)) / len(scores),
                where="pre",
                lw=2,
                color=colour,
                label=f"{label} ({len(scores)}/{len(draws)})",
            )
    if report.threshold is not None:
        ax.axvline(report.threshold, ls="--", color="#333333", label="Detection threshold")
    if report.observed.statistic is not None:
        ax.axvline(report.observed.statistic, ls=":", color="#71368A", lw=2, label="Measured improvement")
    ax.set(
        xlabel="Maximum improvement in weighted squared residuals", ylabel="Fraction at or above score", ylim=(0, 1.04)
    )
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
