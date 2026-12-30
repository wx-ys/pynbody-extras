"""Full-search disk, ring and bar injections under geometry and detector mismatch."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from _comparison import load_source

BROAD_FWHM = 2.8
BREAK = {"profile": "broken_exponential", "h_outer": 1.6, "rb": 5.0, "width": 0.7}
MIXTURES = ("mixture", "mixture_search")
GEOMETRY = ("fixed", "scales", "shapes", "tied", "free")
DISTURBANCES = (
    "profile",
    "spiral",
    "unmodelled_ring",
    "envelope",
    "dust",
    "neighbour",
    "faint",
    "footprint",
    "blur",
    "known_blur",
    "sky",
    "inclined",
    "correlated",
    "empirical",
    "ignored",
    "noise_scale",
)
CASES = ("disk", "ring") + tuple("bar_" + g for g in GEOMETRY) + DISTURBANCES


def components(name):
    """Projected truths in pixel units centred within a central pixel."""
    common = {"x0": 0.18, "y0": -0.13}
    disk = dict(profile="exponential", h=3.1, q=0.64, pa=22.0, flux=1600.0, **common)
    if name == "inclined":
        disk.update(q=0.32)
    if name == "disk":
        return (
            {"bulge": dict(profile="sersic", re=1.3, n=2.0, q=0.82, pa=45.0, flux=700.0, **common)},
            {"disk": dict(disk, flux=115.0)},
        )
    if name == "ring":
        return {"disk": disk}, {
            "ring": dict(profile="ring", sigma=0.8, r0=6.0, q=disk["q"], pa=disk["pa"], flux=80.0, **common)
        }
    return {"disk": disk}, {"bar": dict(profile="ferrers", a=5.2, q=0.32, pa=68.0, alpha=1.5, flux=44.0, **common)}


def setup(name, stage, host, feature, starts, budget, backend):
    """Freeze or release physically defined coordinates on each hypothesis."""
    models = {"null": host}
    key = next(iter(feature))
    if key == "bar" and stage in ("fixed", "scales"):
        models.update({f"bar{pa}": {**host, "bar": dict(feature["bar"], pa=pa)} for pa in (23, 68)})
    else:
        models[key] = host | feature
    options = {}
    free = set()
    if stage != "fixed":
        free.update(("a", "h", "re", "r0"))
    if stage in ("shapes", "tied", "free"):
        free.update(("q", "pa"))
    if stage in ("tied", "free"):
        free.update(("x0", "y0"))
    for label, model in models.items():
        fixed = {}
        bounds = {}
        initial = {}
        for role, definition in model.items():
            initial[role] = {"profile": definition["profile"]}
            for field, value in definition.items():
                if field in ("profile", "flux"):
                    continue
                parameter = f"{role}.{field}"
                if field not in free:
                    fixed[parameter] = value
                elif field in ("x0", "y0"):
                    initial[role][field] = 0.0
                    bounds[parameter] = (-1.2, 1.2)
                elif field == "pa":
                    initial[role][field] = 45.0 if role == "bar" else 12.0
                    bounds[parameter] = (-90.0, 180.0)
                elif field == "q":
                    initial[role][field] = 0.4 if role == "bar" else 0.7
                    bounds[parameter] = (0.18, 0.58) if role == "bar" else (0.22, 0.96)
                else:
                    initial[role][field] = 0.9 * value
                    bounds[parameter] = (0.55 * value, 1.6 * value)
        models[label] = initial
        options[label] = {
            "fixed": fixed,
            "bounds": bounds,
            "shared_center": stage == "tied",
            "starts": starts if free else 1,
            "max_nfev": budget,
            "backend": backend,
        }
    return models, options


def detector(name, host, feature):
    """Use a padded independent fine quadrature before applying the true PSF."""
    import numpy as np

    from pynbodyext.imaging.image import ImageData, gaussian_psf
    from pynbodyext.imaging.image.psf import convolve_psf
    from pynbodyext.imaging.photometry import render

    size = 13 if name == "footprint" else 23
    fwhm, sky, sigma = BROAD_FWHM if name == "known_blur" else 2.0, 3.0, 0.85
    template = ImageData(np.zeros((size, size)), extent=(-size / 2, size / 2) * 2)
    psf = gaussian_psf(fwhm=fwhm)
    assumed = {"variance": sigma**2}

    def predict(component, condition):
        true = gaussian_psf(fwhm=BROAD_FWHM if condition == "blur" else fwhm)
        n = size + len(true) - 1
        pad = ImageData(np.zeros((n, n)), extent=(-n / 2, n / 2) * 2)
        x, y = np.meshgrid(pad.x_centers, pad.y_centers)
        source = host.copy()
        if condition == "profile":
            source["disk"] = dict(source["disk"], **BREAK)
        values = render(pad, source, order=8).data
        if condition == "spiral":
            # Two phase-winding arms with contrast increasing away from the origin.
            radius = np.hypot(x, y)
            phase = np.arctan2(y, x) - 2.7 * np.log1p(radius)
            values = values * (1 + 0.38 * np.cos(2 * phase) * np.minimum(1, radius / 3))
        if condition in ("unmodelled_ring", "envelope", "neighbour"):
            other = {
                "unmodelled_ring": {"profile": "ring", "r0": 4, "sigma": 0.8, "q": 0.65, "pa": 22.0, "flux": 210},
                "envelope": {"profile": "sersic", "re": 7, "n": 2.2, "q": 0.95, "flux": 520},
                "neighbour": {"profile": "gaussian", "sigma": 0.8, "x0": 1.5, "y0": 3.8, "flux": 70},
            }[condition]
            values = values + render(pad, {"extra": other}, order=8).data
        if component:
            values = values + render(pad, component, order=8).data
        if condition == "dust":
            values = values * (1 - 0.52 * np.exp(-0.5 * ((y - 0.38 * x - 0.6) / 0.6) ** 2))
        if condition == "faint":
            values = values * 0.22
        result = convolve_psf(values, true, mode="valid")
        if condition == "sky":
            result += 0.24 + 0.025 * template.x_centers[None, :]
        return template.with_data(result + sky)

    # A ring is the tested component only for the ring-vs-disk experiment.
    condition = "matched" if name in ("ring", "disk") else name
    training = predict({}, "matched")
    null = predict({}, condition)
    injection = predict(feature, condition)
    power = None
    if name in ("correlated", "ignored", "empirical"):
        fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
        power = 1 / (1 + 13 * (np.sin(np.pi * fx) ** 2 + np.sin(np.pi * fy) ** 2)) ** 2
        power *= sigma**2 / power.mean()
        if name == "correlated":
            assumed = {"noise_power": power}
    if name == "noise_scale":
        power = np.full((size, size), (1.7 * sigma) ** 2)
    mask = np.ones(template.shape, bool)
    mask[:2, 0] = False
    return training, null, injection, dict(psf=psf, background=sky, mask=mask, **assumed), power


def mixture(args, host, feature, means, realize, models, options, search):
    """Pair a misspecified search and one that can re-select the host on both sides."""
    if args.disturbance_stage != "fixed" or args.controls != "baseline":
        raise ValueError("Use fixed geometry and baseline controls for the two-law mixture.")
    reference = "null"
    if search:
        other = {"disk": dict(host["disk"], **BREAK)}
        extra, choices = setup("profile", "fixed", other, feature, args.starts, args.max_nfev, args.backend)
        models.update({"broken_" + k: v for k, v in extra.items()})
        options.update({"broken_" + k: v for k, v in choices.items()})
        reference = ("null", "broken_null")

    import numpy as np

    # Use external realizations so host labels remain paired and auditable.
    tags, samples = {}, {}
    streams = np.random.SeedSequence(args.seed, spawn_key=(91,)).spawn(3)
    for arm, seed in zip(("training", "null", "alternative"), streams, strict=True):
        rng = np.random.default_rng(seed)
        count = args.train if arm == "training" else args.draws
        tags[arm] = rng.choice(["smooth", "broken"], size=count).tolist()
        samples[arm] = [realize(means[tag][int(arm == "alternative")], rng) for tag in tags[arm]]
    return reference, tags, samples


def strata(tags, result):
    """Condition test rates on the realized host after a single pooled calibration."""
    from pynbodyext.imaging.photometry._statistics import rate

    groups = {}
    for label in ("smooth", "broken"):
        groups[label] = {}
        for arm, trials in (("null", result.null.draws), ("alternative", result.alternative.draws)):
            selected = [d for h, d in zip(tags[arm], trials, strict=True) if h == label]
            hits = [d for d in selected if d.status == "detected"]
            misses = sum(d.status == "not_detected" for d in selected)
            groups[label][arm] = {
                "detections": asdict(rate(len(hits), misses, len(selected), result.confidence)),
                "selected_broken_null": sum(d.reference == "broken_null" for d in selected),
                "hits_at_68": sum(d.winner.endswith("bar68") for d in hits),
            }
    return groups


def projected_truth(name, host, feature):
    """Restrict comparisons to projected parameters defined on each host."""
    key, pars = next(iter(feature.items()))
    if name == "dust":
        # An obscured source is no longer in the fitted family.
        return key, {}
    if name in MIXTURES:
        return key, {"bar.flux": pars["flux"]}
    truth = {key + "." + k: v for k, v in pars.items() if k not in ("profile", "alpha")}
    if name == "faint":
        truth[key + ".flux"] *= 0.22
    if "disk" in host and name not in ("profile", "spiral"):
        truth["disk.h"] = host["disk"]["h"]
    if key == "bar" and name not in ("profile", "spiral", "unmodelled_ring", "envelope", "neighbour"):
        truth["Bar/T"] = pars["flux"] / (pars["flux"] + host["disk"]["flux"])
    return key, truth


def run(name, args):
    import numpy as np

    from pynbodyext.imaging.photometry import Injection, calibrate

    start = perf_counter()
    host, feature = components(name)
    stage = name.removeprefix("bar_") if name.startswith("bar_") else args.disturbance_stage
    models, options = setup(name, stage, host, feature, args.starts, args.max_nfev, args.backend)
    training, null, alternative, settings, power = detector(name, host, feature)
    if args.controls != "baseline":
        if name not in ("profile", "spiral", "unmodelled_ring", "envelope", "neighbour"):
            raise ValueError("Use matched or corrected controls only for additive host mismatches.")
        if args.controls == "corrected":
            # Oracle experiment: subtract only the known convolved mismatch.
            settings["background"] += null.data - training.data
        training = null
    key, truth = projected_truth(name, host, feature)

    def realize(mean, rng):
        white = rng.standard_normal(mean.shape)
        delta = 0.85 * white if power is None else np.fft.ifft2(np.fft.fft2(white) * np.sqrt(power)).real
        return mean.with_data(mean.data + delta)

    observed = realize(alternative, np.random.default_rng(args.seed + 1))
    validation_null = null
    alternative_source = Injection(alternative, truth)
    reference = "null"
    if name in MIXTURES:
        _, plain, added, _, _ = detector("profile", host, feature)
        reference, hosts, samples = mixture(
            args,
            host,
            feature,
            {"smooth": (null, alternative), "broken": (plain, added)},
            realize,
            models,
            options,
            name == "mixture_search",
        )
        training, validation_null = samples["training"], samples["null"]
        alternative_source = [Injection(image, truth) for image in samples["alternative"]]
    elif power is not None:
        # Give the three correlation experiments identical validation
        # observations. Only training and the working metric can differ.
        streams = np.random.SeedSequence(args.seed, spawn_key=(44,)).spawn(2)
        a, b = map(np.random.default_rng, streams)
        validation_null = [realize(null, a) for _ in range(args.draws)]
        alternative_source = [Injection(realize(alternative, b), truth) for _ in range(args.draws)]
    result = calibrate(
        observed,
        models,
        options=options,
        reference=reference,
        train=args.train,
        draws=args.draws,
        null=training,
        validation_null=validation_null,
        alternative=alternative_source,
        # With a diagonal working metric, generate correlated training
        # images only in the matched empirical calibration.
        noise=realize if name == "empirical" else None,
        workers=args.workers,
        seed=args.seed,
        fit_seed=34,
        alpha=args.alpha,
        level=args.level,
        **settings,
    )
    fpr = result.fpr
    completeness = result.completeness
    for rate in fpr, completeness:
        assert rate.total == rate.detected + rate.not_detected + rate.inconclusive == args.draws
    references = {reference} if isinstance(reference, str) else set(reference)
    label = "bar68" if "bar68" in models else key
    recovered = result.alternative.parameters.get(label, {})
    row = {
        "case": name,
        "controls": args.controls,
        "train": args.train,
        "draws": args.draws,
        "seed": args.seed,
        "alpha": args.alpha,
        "level": args.level,
        "backend": args.backend,
        "stage": stage,
        "training_failures": sum(s.statistic is None for s in result.training),
        "threshold": result.threshold,
        "bounds": result.threshold_bounds,
        "threshold_ci": result.threshold_ci,
        "fpr": asdict(fpr),
        "completeness": asdict(completeness),
        "detected": result.decision,
        "parameters": {k: asdict(value) for k, value in recovered.items()},
        "detections_by_model": {
            k: sum(d.status == "detected" and d.winner == k for d in result.alternative.draws)
            for k in sorted(models.keys() - references)
        },
        "seconds": perf_counter() - start,
    }
    if name in MIXTURES:
        row["hosts"] = hosts
        row["strata"] = strata(hosts, result)
    print(
        name,
        stage,
        row["training_failures"],
        result.threshold_bounds,
        fpr.detected,
        fpr.inconclusive,
        completeness.detected,
        completeness.inconclusive,
        round(row["seconds"], 2),
        flush=True,
    )
    if args.output:
        save(args, row, models, options, result)


def save(args, row, models, options, result):
    import numpy as np

    # Preserve the order within each stream so solver changes can be
    # checked on the same draws, including failures and near ties.
    row["search"] = {
        "models": models,
        "options": options,
        "fit_seed": result.fit_seed,
        "statistic": result.statistic,
        "reference": result.reference,
        "workers": args.workers,
    }
    row["records"] = {
        "training": [asdict(d) for d in result.training],
        "null": [asdict(d) for d in result.null.draws],
        "alternative": [asdict(d) for d in result.alternative.draws],
    }

    # Encode open interval ends explicitly in the machine-readable report.
    def finite(value):
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [finite(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value

    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / f"{row['case']}.json"
    path.write_text(json.dumps(finite(row), indent=2, allow_nan=False), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--cases", choices=CASES + MIXTURES, nargs="+", default=CASES)
    parser.add_argument("--disturbance-stage", choices=GEOMETRY, default="fixed")
    parser.add_argument(
        "--controls",
        choices=("baseline", "matched", "corrected"),
        default="baseline",
        help="Smooth training host, matched training host, or matched plus known host correction.",
    )
    parser.add_argument("--train", type=int, default=39)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--level", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1731)
    parser.add_argument("--starts", type=int, default=2)
    parser.add_argument("--max-nfev", type=int, default=65)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backend", default="projected")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    load_source(args.source, (), threads=1)
    print(vars(args))
    print("case geometry failed_train cutoff_bounds false_positives unknown_null hits unknown_injected seconds")
    for name in args.cases:
        run(name, args)


if __name__ == "__main__":
    main()
