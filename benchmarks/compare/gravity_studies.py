"""Study correction tables, expansion bases, worker counts or errors on independent samples.

Run at the repository root with the native extension built. Each study
uses fixed synthetic inputs and records one JSON object per line.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def uniform(seed):
    """Share the fixed problem size, softening and probes with the timing sweep."""
    return {
        "seed": seed,
        "n": 10000,
        "distribution": "uniform",
        "queries": 256,
        "kernel": "Spline",
        "mixed": False,
        "softening": 0.002,
    }


def validation_cases():
    """Freeze a subset of the measured settings before testing new samples."""
    for method in ("tree", "fmm"):
        for angle in (0.35, 0.5):
            yield {"method": method, "threads": 4, "theta": angle, "multipole_order": 5, "leaf_capacity": 8}
    mesh = {"method": "p3m", "threads": 4, "box_size": 1.0, "assignment": "pcs"}
    for n in (48, 80):
        for shift in (False, True):
            yield {**mesh, "mesh": n, "interlace": shift}
    yield {**mesh, "mesh": 80, "interlace": False, "split_scale": 1.25 / 48}


_VALIDATION_SEEDS = range(58925, 58941)


def validation(seeds=_VALIDATION_SEEDS):
    """Repeat accuracy checks without timing or reselecting the candidates.

    Full-particle samples come from the original unblocked self computation.
    Sending only the sampled targets through FMM would change its receiver
    geometry and the force errors. Only the direct references take that shortcut.
    """
    import numpy as np
    from gravity_solvers import error, sample

    from pynbodyext.gravity import Gravity, KernelKind

    def fields(result, index=...):
        return {"potential": result.potential[index], "acceleration": result.acceleration[index]}

    for seed in seeds:
        spec = uniform(seed)
        x, m, h, q, rows = sample(spec)
        g = Gravity(x, m, h, KernelKind.Spline, multipole_order=5)
        references = {}
        for name, method in (("isolated", "direct"), ("periodic", "ewald")):
            options = {"method": method, "threads": 4}
            if name == "periodic":
                options.update(box_size=1.0, tolerance=1e-13)
            field = g.prepare(**options)
            matched = field.evaluate(x[rows], source_indices=rows, target_softening=np.full(len(rows), h))
            references[name] = options, fields(field.evaluate(q)), fields(matched)
        for cfg in validation_cases():
            field = g.prepare(**cfg)
            scope = field.diagnostics["boundary"]
            options, probes, particles = references[scope]
            yield {
                **spec,
                "boundary": scope,
                "options": cfg,
                "reference": options,
                "query_error": error(fields(field.evaluate(q)), probes),
                "self_error": error(fields(field.evaluate(), rows), particles),
            }
            del field


def threads():
    """Compare the same cached queries over all permutations of 1, 2 and 4 workers."""
    import numpy as np
    from gravity_solvers import sample

    from pynbodyext.gravity import Gravity, KernelKind

    def check(a, b):
        np.testing.assert_allclose(a.potential, b.potential, atol=3e-13, rtol=5e-14)
        np.testing.assert_allclose(a.acceleration, b.acceleration, atol=5e-12, rtol=5e-14)

    spec = uniform(58924)
    x, m, h, q, _ = sample(spec)
    g = Gravity(x, m, h, KernelKind.Spline)
    # Mirror order across six passes. Setup, cache preparation and the
    # one-shot warming call per configuration are outside all timers.
    order = [(1, 2, 4), (4, 2, 1), (2, 4, 1), (1, 4, 2), (4, 1, 2), (2, 1, 4)]
    for method in ("direct", "tree", "fmm", "p3m", "treepm", "fmmpm"):
        cfg = {"method": method}
        if method in ("tree", "fmm", "treepm", "fmmpm"):
            cfg.update(theta=0.5, multipole_order=5, leaf_capacity=8)
        if method in ("p3m", "treepm", "fmmpm"):
            cfg.update(mesh=48, box_size=1.0, assignment="pcs")
        fields = {t: g.prepare(threads=t, **cfg) for t in (1, 2, 4)}
        ref = fields[1].evaluate(q)
        full = fields[1].evaluate()
        for t in (2, 4):
            check(fields[t].evaluate(q), ref)
            check(fields[t].evaluate(), full)
        timings = {t: {"warm": [], "all": []} for t in fields}
        for perm in order:
            for t in perm:
                field = fields[t]
                t0 = perf_counter()
                probe = field.evaluate(q)
                t1 = perf_counter()
                entire = field.evaluate()
                t2 = perf_counter()
                timings[t]["warm"].append(t1 - t0)
                timings[t]["all"].append(t2 - t1)
                check(probe, ref)
                check(entire, full)
                del probe, entire
        for t, results in timings.items():
            d = {name + "_s": median(values) for name, values in results.items()}
            yield {**spec, "options": {**cfg, "threads": t}, "timings": results, **d}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["table", "basis", "threads", "validation"])
    parser.add_argument("--output", type=Path, required=True, help="New JSON Lines file.")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    # Set the ceilings before importing NumPy or the native runtime.
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE")
    if args.study == "basis":
        from _gravity_basis import run
    elif args.study == "table":
        from _gravity_tables import run
    else:
        run = validation if args.study == "validation" else threads
    with args.output.open("x", encoding="utf-8") as stream:
        for row in run():
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
