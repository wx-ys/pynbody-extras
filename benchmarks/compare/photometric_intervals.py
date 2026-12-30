"""Measure nonlinear bootstrap coverage on independent detector realizations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

from _comparison import load_source
from photometric_injections import components, detector, setup


def _batch(first, *, case, args):
    """Inject a disk on a finite footprint, optionally with a second component."""
    import numpy as np

    from pynbodyext.imaging.photometry import bootstrap

    host, feature = components(case)
    models, options = setup(case, "shapes" if case == "bar" else "free", host, feature, args.starts, 65, args.backend)
    _, control, injected, settings, power = detector(case, host, feature)
    label = "bar" if case == "bar" else "null"
    expected = injected if label == "bar" else control
    truth = {f"disk.{key}": host["disk"][key] for key in ("h", "q", "pa", "flux")}
    if label == "bar":
        truth.update({"bar." + k: feature["bar"][k] for k in ("a", "q", "pa", "flux")})
        truth["Bar/T"] = truth["bar.flux"] / (truth["disk.flux"] + truth["bar.flux"])
    else:
        truth.update({"disk." + k: host["disk"][k] for k in ("x0", "y0")})
    rows = {key: [] for key in truth}
    failures = []
    missed = 0
    for i in range(first, min(first + 4, args.experiments)):
        stream = np.random.SeedSequence(args.seed, spawn_key=(i,))
        observation, inner = stream.spawn(2)
        z = np.random.default_rng(observation).standard_normal(expected.shape)
        delta = 0.85 * z if power is None else np.fft.ifft2(np.fft.fft2(z) * np.sqrt(power)).real
        image = expected.with_data(expected.data + delta)
        try:
            result = bootstrap(
                image,
                models[label],
                fit_seed=34,
                seed=int(inner.generate_state(1)[0]),
                draws=args.inner,
                level=0.90,
                workers=args.workers,
                **options[label],
                **settings,
            )
        except ValueError as exc:
            if "needs a converged, accepted measurement" not in str(exc):
                raise
            failures.append(i)
            continue
        missed += len(result.failed)
        for key, injected in truth.items():
            target = injected
            interval = result.intervals[key]
            if key.endswith(".pa") and np.isfinite(interval.estimate):
                target += 180 * round((interval.estimate - target) / 180)
            identifiable = key not in result.fit.unidentified and np.isfinite(interval.estimate)
            bias = interval.estimate - target if identifiable else None
            width = None if interval.interval is None else interval.interval[1] - interval.interval[0]
            rows[key].append((interval.contains(target), bias, width, interval.n))
    return first, rows, failures, missed


def experiment(case, args):
    """Assign seeds by observation and reduce batches in the same order for every job count."""
    start = perf_counter()
    rows, failures, missed = {}, [], 0
    with ExitStack() as stack:
        log = None
        if args.output:
            args.output.mkdir(exist_ok=True, parents=True)
            path = args.output / (case + ".batches.jsonl")
            log = stack.enter_context(path.open("w", encoding="utf8"))
            print(json.dumps(vars(args), default=str), file=log, flush=True)
        dispatch = map
        if args.jobs > 1:
            pool = stack.enter_context(ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")))
            dispatch = pool.map
        run = partial(_batch, case=case, args=args)
        for batch in dispatch(run, range(0, args.experiments, 4)):
            first, values, failed, lost = batch
            if log is not None:
                print(json.dumps(batch, allow_nan=False), file=log, flush=True)
            failures.extend(failed)
            missed += lost
            for key, entries in values.items():
                rows.setdefault(key, []).extend(entries)
            count = min(first + 4, args.experiments)
            print(case, count, "elapsed", round(perf_counter() - start, 2), flush=True)
    return {
        "case": case,
        "seed": args.seed,
        "backend": args.backend,
        "level": 0.90,
        "experiments": args.experiments,
        "inner": args.inner,
        "starts": args.starts,
        "failed_measurements": failures,
        "failed_refits": missed,
        "attempted_refits": (args.experiments - len(failures)) * args.inner,
        "parameters": {key: summary(values, args.experiments) for key, values in rows.items()},
        "elapsed": perf_counter() - start,
    }


def summary(rows, n):
    import numpy as np

    from pynbodyext.imaging.photometry._statistics import rate

    contained = [row[0] for row in rows]
    bias = [row[1] for row in rows if row[1] is not None]
    widths = [row[2] for row in rows if row[2] is not None]
    return {
        "coverage": asdict(rate(contained.count(True), contained.count(False), n, 0.95)),
        "bias": float(np.mean(bias)) if bias else None,
        "bias_n": len(bias),
        "median_width": float(np.median(widths)) if widths else None,
        "width_n": len(widths),
        "estimable_refits": sum(row[3] for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    cases = ["matched", "correlated", "ignored", "blur", "known_blur", "bar"]
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    parser.add_argument("--experiments", type=int, default=32)
    parser.add_argument("--inner", type=int, default=39)
    parser.add_argument("--starts", type=int, default=1)
    parser.add_argument("--backend", default="projected")
    parser.add_argument("--workers", type=int, default=1, help="Threads for inner refits.")
    parser.add_argument("--jobs", type=int, default=1, help="Processes for independent observations.")
    parser.add_argument("--seed", type=int, default=586819)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.jobs > 1 and args.workers > 1:
        parser.error("Choose either outer processes or inner threads.")
    if min(args.inner, args.experiments, args.starts, args.workers, args.jobs) < 1:
        parser.error("Use positive sample, start and worker counts.")
    load_source(args.source, (), threads=1)
    for case in args.cases:
        result = experiment(case, args)
        print(
            case,
            "failed measurements",
            len(result["failed_measurements"]),
            "failed/attempted refits",
            result["failed_refits"],
            result["attempted_refits"],
            flush=True,
        )
        for key, values in result["parameters"].items():
            rate = values["coverage"]
            print(
                key,
                "covered missed unknown bias",
                rate["detected"],
                rate["not_detected"],
                rate["inconclusive"],
                values["bias"],
                flush=True,
            )
        if args.output:
            path = args.output / (case + ".json")
            path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
