"""Cost and accuracy of a disk-backed fixed-field inversion on synthetic stars."""

import argparse
import gc
import json
import tempfile
import tracemalloc
from pathlib import Path
from time import perf_counter

from _comparison import load_source


def sample(n, args):
    import numpy as np

    from pynbodyext import properties as p

    # Keep the distribution of sites fixed across fields. The local radial
    # acceleration sets a launch speed scale, not a circular orbit in a bar.
    if args.rotating:
        from itertools import product

        cloud = np.random.default_rng(611).normal(size=(1024, 3)) * [1.1, 0.60, 0.43]
        source = np.vstack([cloud * sign for sign in product((-1, 1), repeat=3)])
        model = p.fit_potential(
            source, np.full(len(source), 1.0e10 / len(source)), scale_radius=1.0, basis="plummer", nmax=3, lmax=4
        )
    else:
        model = p.fit_potential([[1, 0, 0]], [1.0e10], scale_radius=1.0, basis="plummer", nmax=0, lmax=0)
    rng = np.random.default_rng(104)
    q = rng.normal(size=(n, 3))
    r = rng.uniform(0.7, 3.0, n)
    q *= (r / np.linalg.norm(q, axis=1))[:, None]
    v = np.cross(q, rng.normal(size=q.shape))
    vc = np.sqrt(-np.sum(np.asarray(model.acceleration(q)) * q, axis=1))
    v *= (vc * rng.uniform(0.7, 1.05, n) / np.linalg.norm(v, axis=1))[:, None]
    return model, q, v, r


def measure(data, trace):
    def stage(name, task):
        gc.collect()
        if trace:
            tracemalloc.start()
        try:
            start = perf_counter()
            product = task()
            elapsed = perf_counter() - start
            peak = tracemalloc.get_traced_memory()[1] / 2**20 if trace else None
        finally:
            if trace:
                tracemalloc.stop()
        data[name] = {"s": elapsed, "peak_mib": peak}
        print(f"{name:18} {elapsed:9.3f} s" + (f"    traced {peak:9.2f} MiB" if trace else ""), flush=True)
        return product

    return stage


def recover(lib, observed, r, args, stage):
    import numpy as np

    n = lib.n_columns
    actual = lib.valid * (1 + 0.35 * np.sin(4 * r))
    actual /= actual.sum()
    target = stage("predict", lambda: observed.predict(actual))
    assert (
        abs(
            float(target.losvd.sum())
            + target.budget["velocity_loss"]
            + target.budget["outside"]
            + target.budget["psf_loss"]
            - 1
        )
        < 1.0e-11
    )

    def assemble(stream=False):
        return [
            observed.constraint(k, target, error=e, stream=stream)
            for k, e in (("F", 1.0), ("Fv", 100.0), ("Fv2", 1.0e4))
        ]

    constraints = stage("assemble", assemble)

    # Ridge weight scales with library size. Compare residuals independently of the penalty.
    def solve(stream=False):
        blocks = assemble(True) if stream else constraints
        return lib.fit(*blocks, total_mass=1.0, regularization=0.0002 * n, solver="projected", tolerance=1.0e-6)

    fit = stage("fit", solve)
    assert (fit.weights >= 0).all() and abs(float(fit.weights.sum()) - 1) < 1e-10
    data = {
        "iterations": fit.iterations,
        "solver_check": fit.solver_check,
        "effective": fit.effective_orbits,
        "residual_norm": float(np.sqrt(fit.chi2)),
        "starting_norm": float(
            np.sqrt(
                sum(np.sum(((c.matrix @ (lib.valid / lib.valid.sum()) - c.target) / c.error) ** 2) for c in constraints)
            )
        ),
    }
    assert data["residual_norm"] <= data["starting_norm"] * 1.00001
    if args.stream:

        def stream():
            op = observed.matrix("F", stream=True)
            return op @ actual, op.T @ np.asarray(target.F).ravel()

        f, adj = stage("stream_pair", stream)
        np.testing.assert_allclose(f, target.F.ravel(), atol=1e-14)
        np.testing.assert_allclose(adj, constraints[0].matrix.T @ np.asarray(target.F).ravel(), atol=1e-14)
    if args.stream_fit:
        streamed = stage("stream_fit", lambda: solve(True))
        np.testing.assert_allclose(streamed.weights, fit.weights, rtol=2e-5, atol=1e-6 / n)
    return data


def trial(n, args, root, trace=False):
    import numpy as np

    from pynbodyext import properties as p, viz
    from pynbodyext.analysis.orbits import PreparedOrbitField
    from pynbodyext.analysis.schwarzschild import OrbitContributions, OrbitLibrary

    model, q, v, r = sample(n, args)
    method = args.method or ("yoshida4" if args.rotating else "leapfrog")
    clock = {
        "method": method,
        "dt": 0.5 / args.substeps,
        "steps": args.steps * args.substeps,
        "stride": args.substeps,
        "pattern_speed": 25.0 if args.rotating else 0.0,
    }
    psf = np.outer([1, 2, 1], [1, 2, 1]) if args.psf else None
    starts = p.orbit_starts(q, v)
    camera = viz.Camera([0, 0, 0], [0, 0.6, 0.8], 5.0, 8.0, (12, 12))
    data = {
        "orbits": n,
        **clock,
        "max_samples": args.samples,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "threads": args.threads,
        "backend": args.backend,
        "trace": trace,
        "classify": args.classify,
        "psf": args.psf,
    }
    print(f"Orbits {n:,}", flush=True)

    stage = measure(data, trace)

    def integrate_only():
        # A separate serial batch reference to isolate the cost of the existing integrator.
        prepared = PreparedOrbitField(model, backend=args.backend)
        for i in range(0, n, args.batch_size):
            sl = slice(i, i + args.batch_size)
            track = p.integrate_orbit(prepared, q[sl], v[sl], **clock)
            assert np.isfinite(track.max_relative_error).all()
            del track

    if args.reference:
        stage("integrate_only", integrate_only)
    path = root / "library.h5"
    lib = stage(
        "library",
        lambda: p.build_library(
            model,
            starts,
            **clock,
            classify=args.classify,
            max_samples=args.samples,
            batch_size=args.batch_size,
            backend=args.backend,
            workers=args.workers,
            path=path,
        ),
    )
    data.update(
        valid=int(lib.valid.sum()),
        candidates=lib.family_counts,
        status=lib.status_counts,
        invariant=lib.invariant,
        drift_median=float(np.median(lib.max_relative_error)),
        drift_max=float(np.max(lib.max_relative_error)),
        median_cycles=float(np.median(lib.effective_cycles)),
        drift_p99=float(np.percentile(lib.max_relative_error, 99)),
        phase_mib=path.stat().st_size / 2**20,
    )
    if args.library_only:
        print(json.dumps(data, sort_keys=True), flush=True)
        return data
    assert lib.valid.mean() > 0.98, "Check invariant drift with --library-only before fitting."
    lib = OrbitLibrary.load(path, lazy=True)
    axes = (np.linspace(-3.5, 3.5, 13),) * 3
    density = stage("intrinsic", lambda: lib.intrinsic(axes, moments=False, path=root / "cells.h5"))
    observed = stage(
        "projection",
        lambda: lib.project(camera, psf=psf, velocity_edges=np.linspace(-180, 180, 19), path=root / "view.h5"),
    )
    data.update(
        intrinsic_mib=(root / "cells.h5").stat().st_size / 2**20,
        projected_mib=(root / "view.h5").stat().st_size / 2**20,
        intrinsic_nnz=density.nnz,
        projected_nnz=observed.nnz,
        sparse_mib=observed.matrix_bytes / 2**20,
        dense_mib=(18 + 3) * 12 * 12 * n * 8 / 2**20,
    )
    observed = OrbitContributions.load(root / "view.h5", lazy=True)
    for block in (observed, density):
        np.testing.assert_allclose(
            (block.coverage + block.outside + block.psf_loss)[lib.valid], 1.0, atol=2e-14, rtol=0
        )
    data.update(recover(lib, observed, r, args, stage))
    print(json.dumps(data, sort_keys=True), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--orbits", type=int, nargs="+", default=[1000])
    parser.add_argument("--steps", type=int, default=512, help="Number of saved half-Myr intervals.")
    parser.add_argument("--substeps", type=int, default=1, help="Integration steps per saved interval.")
    parser.add_argument(
        "--method",
        choices=("leapfrog", "yoshida4"),
        help="Defaults to fourth order for --rotating and leapfrog otherwise.",
    )
    parser.add_argument(
        "--library-only", action="store_true", help="Measure the library and drift even for poorly resolved launches."
    )
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--reference", action="store_true", help="Also time the unmodified integration alone.")
    parser.add_argument("--stream", action="store_true", help="Validate streaming forward and adjoint products.")
    parser.add_argument(
        "--stream-fit", action="store_true", help="Compare with a complete disk-streaming optimization."
    )
    parser.add_argument("--rotating", action="store_true", help="Use a rotating triaxial expansion.")
    parser.add_argument("--classify", action="store_true", help="Include frequency evidence in library construction.")
    parser.add_argument("--psf", action="store_true", help="Apply a separable three-pixel PSF to all raw channels.")
    parser.add_argument("--memory", action="store_true", help="Trace one extra run per size, excluded from timings.")
    parser.add_argument("--backend", choices=("auto", "numpy", "native"), default="auto")
    parser.add_argument("--save", type=Path, help="Create a new JSON report.")
    args = parser.parse_args()
    if (
        min(
            *args.orbits,
            args.repeats,
            args.steps,
            args.substeps,
            args.samples,
            args.batch_size,
            args.workers,
            args.threads,
        )
        < 1
    ):
        parser.error("Use positive sizes.")
    load_source(args.source, (), threads=args.threads)
    root = Path(".cache")
    root.mkdir(exist_ok=True)
    results = []
    # Exclude lazy imports, HDF5 setup and the first call of each solver.
    with tempfile.TemporaryDirectory(dir=root, prefix="orbit-bench-") as directory:
        trial(min(128, args.orbits[0]), args, Path(directory))
    for n in args.orbits:
        for i in range(args.repeats + int(args.memory)):
            with tempfile.TemporaryDirectory(dir=root, prefix="orbit-bench-") as directory:
                results.append(trial(n, args, Path(directory), trace=i == args.repeats))
    if args.save:
        with args.save.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
