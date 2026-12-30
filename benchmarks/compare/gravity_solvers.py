"""Compare prepared gravity solvers in fresh processes and report error tails.

Run from the project root, for example

    uv run --no-sync python benchmarks/compare/gravity_solvers.py \
        --sizes 1000 10000 --methods direct tree fmm --threads 1 4 \
        --theta 0.4 0.6 --orders 3 5 --output .cache/isolated.jsonl

All data are synthetic. The parent process keeps one reference array per
physical problem. Each worker's peak includes imports, inputs and outputs,
but excludes the separate reference process. A PM-only case measures the
assigned mesh density and has a separate accuracy class.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _peak import peak_mib

from pynbodyext.kernels.gravity_options import EWALD, EXPANSIONS, FMM, HYBRID, ISOLATED, MESH, PERIODIC

_METHODS = (*ISOLATED, *PERIODIC)


def sample(spec):
    """Generate identical positions, masses and query points for each worker."""
    import numpy as np

    rng = np.random.default_rng(spec["seed"])
    n = spec["n"]
    x = rng.random((n, 3))
    shape = spec["distribution"]
    if shape == "clustered":
        k = 3 * n // 4
        x[:k] = rng.normal([0.78, 0.43, 0.57], 0.028, (k, 3))
    elif shape == "zoom":
        k = n // 2
        x[:k] = rng.normal([0.52, 0.49, 0.51], 0.006, (k, 3))
    elif shape == "lattice":
        side = round(n ** (1 / 3))
        if side**3 != n:
            raise ValueError("lattice requires a perfect cube")
        grid = np.indices((side,) * 3).reshape(3, -1).T
        x = (grid + 0.5) / side
    m = np.ones(n) if shape == "lattice" else rng.lognormal(0, 0.8, n)
    if shape == "zoom":
        m[n // 2 :] *= 1e3
    m /= m.sum()
    h = None if spec["kernel"] == "No" else spec["softening"]
    if spec["mixed"]:
        h = np.linspace(h / 3, h, n)
    q = spec["queries"]
    probes = rng.random((q, 3))
    if shape in ("clustered", "zoom"):
        count = min(q // 2, n)
        probes[:count] = x[:count] + rng.normal(0, 0.001, (count, 3))
    # The origin is a void centre even for odd lattices where the box
    # centre itself can be an unsoftened source.
    probes[0] = 0.0 if shape == "lattice" else 0.5
    return x, m, h, probes, rng.choice(n, min(n, q), replace=False)


def arrange(layout, x, m, h, rows):
    """Change source storage only. Keep the matched targets in their original order."""
    import numpy as np

    if layout == "columns":
        return np.asfortranarray(x), m, h, rows
    if layout != "morton":
        raise ValueError("Unknown source layout")
    # Quantize a unit box to ten bits per axis. Only the sort keys
    # use wrapped coordinates, never the physical pair displacements.
    keys = np.zeros(len(x), dtype=np.uint32)
    for axis in range(3):
        u = np.minimum(1023, np.remainder(x[:, axis], 1.0) * 1024).astype(np.uint32)
        for bit in range(10):
            keys |= ((u >> bit) & 1) << (axis + 3 * bit)
    order = np.argsort(keys, kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(x))
    return x[order], m[order], h[order] if np.ndim(h) else h, inverse[rows]


def _timed(call):
    t = perf_counter()
    value = call()
    return value, perf_counter() - t


def measure(spec):
    import numpy as np
    import scipy

    from pynbodyext import _native
    from pynbodyext.gravity import Gravity, KernelKind, MeshRefinement

    if Path(_native.__file__).resolve().parent != _ROOT / "pynbodyext":
        raise RuntimeError("Build the native extension in this worktree before measuring.")
    x, m, h, q, rows = sample(spec)
    args = spec["options"].copy()
    if "refinement" in args:
        args["refinement"] = MeshRefinement(**args["refinement"])
    data = {
        "baseline_mib": peak_mib(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": sys.version.split()[0],
        "platform": sys.platform,
    }
    layout = spec.get("layout", "input")
    data["layout_s"] = 0.0
    if layout != "input":
        (x, m, h, rows), data["layout_s"] = _timed(lambda: arrange(layout, x, m, h, rows))
    g, data["copy_s"] = _timed(lambda: Gravity(x, m, h, KernelKind[spec["kernel"]]))
    field, data["build_s"] = _timed(lambda: g.prepare(**args))
    data["built_mib"] = peak_mib()
    names = ("potential", "acceleration", "tidal") if spec["tidal"] else ("potential", "acceleration")

    def query():
        return field.evaluate(q, quantities=names)

    first, data["first_s"] = _timed(query)
    samples = []
    for _ in range(spec["repeats"]):
        result, elapsed = _timed(query)
        samples.append(elapsed)
        for name in names:
            np.testing.assert_array_equal(getattr(first, name), getattr(result, name))
    data["warm_s"] = median(samples) if samples else None
    data["samples_s"] = samples
    data["query_peak_mib"] = peak_mib()
    data["query_diagnostics"] = first.diagnostics
    if spec.get("reference"):
        sample_points = field.evaluate(
            x[rows],
            source_indices=rows,
            quantities=names,
            target_softening=None if g.softening is None else g.softening[rows],
        )
        data["self_values"] = {name: getattr(sample_points, name).tolist() for name in names}
    if spec["full"]:
        full, data["self_s"] = _timed(lambda: field.evaluate(quantities=names))
        data["self_values"] = {name: getattr(full, name)[rows].tolist() for name in names}
        data["self_diagnostics"] = full.diagnostics
        data["self_peak_mib"] = peak_mib()
        a = full.acceleration
        denom = float(m @ np.linalg.norm(a, axis=1))
        data["absolute_net_force"] = float(np.linalg.norm(m @ a))
        data["net_force_fraction"] = data["absolute_net_force"] / denom if denom > 0 else None
    data["peak_mib"] = peak_mib()
    data["values"] = {name: getattr(first, name).tolist() for name in names}
    return data


def _stats(a):
    import numpy as np

    if not len(a):
        return None
    return dict(zip(("median", "p95", "p99", "max"), np.quantile(a, [0.5, 0.95, 0.99, 1]).tolist(), strict=True))


def error(values, reference):
    """Per-position Euclidean errors, with Frobenius norms for tensors."""
    import numpy as np

    result = {}
    for key, raw in values.items():
        ref = np.asarray(reference[key]).reshape(len(raw), -1)
        actual = np.asarray(raw).reshape(ref.shape)
        delta = np.linalg.norm(actual - ref, axis=1)
        amplitude = np.linalg.norm(ref, axis=1)
        # G, M and L are unity. A whole zero-force lattice has no
        # nonzero sample maximum to use as a relative scale.
        threshold = max(1.0, float(np.max(amplitude))) * 1e-12
        resolved = amplitude > threshold
        norm = np.linalg.norm(ref)
        result[key] = {
            "absolute": _stats(delta),
            "relative": _stats(delta[resolved] / amplitude[resolved]),
            "relative_floor": threshold,
            "near_zero": int((~resolved).sum()),
            "near_zero_absolute": _stats(delta[~resolved]),
            "relative_l2": float(np.linalg.norm(delta) / norm) if norm and resolved.any() else None,
        }
    return result


def worker(spec):
    threads = str(spec["options"]["threads"])
    env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_DYNAMIC="FALSE", MPLBACKEND="Agg")
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker"]
    p = subprocess.run(cmd, input=json.dumps(spec).encode(), env=env, stdout=subprocess.PIPE, check=True)
    return json.loads(p.stdout)


def configurations(args, method):
    tree = method == "tree" or method in EXPANSIONS
    splits = args.scales if method in HYBRID or method in EWALD else [None]
    for threads, theta, order, mesh, scale, capacity in itertools.product(
        args.threads,
        args.theta if tree else [None],
        args.orders if tree else [None],
        args.mesh if method in MESH else [None],
        splits,
        args.target_capacity if method in FMM else [None],
    ):
        options = {"method": method, "threads": threads}
        if args.block_size is not None:
            options["block_size"] = args.block_size
        if method in PERIODIC:
            options["box_size"] = 1.0
        if tree:
            options.update(theta=theta, multipole_order=order, leaf_capacity=args.capacity)
        if capacity is not None:
            options["target_leaf_capacity"] = capacity
        if mesh is not None:
            options.update(mesh=mesh, assignment=args.assignment, interlace=args.interlace)
            if args.fft_workers is not None:
                options["fft_workers"] = args.fft_workers
        if scale is not None:
            options["split_scale"] = scale
        if method in HYBRID and args.cutoff is not None:
            options["cutoff"] = args.cutoff
        if method == "fmm" and (args.rtol or args.atol):
            options.update(error_policy=args.error_policy, rtol=args.rtol, atol=args.atol)
        if (method in HYBRID or method in EWALD) and args.tolerance is not None:
            options["tolerance"] = args.tolerance
        yield options
        if method == "p3m" and args.refinement:
            x, y, z, width, count = args.refinement
            patch = {"centre": [x, y, z], "width": width, "mesh": int(count)}
            yield {**options, "refinement": patch}


def cases(args):
    for n, dist, scope in itertools.product(args.sizes, args.distribution, ("isolated", "periodic")):
        methods = [name for name in args.methods if (name in PERIODIC) == (scope == "periodic")]
        if not methods:
            continue
        base = {
            "n": n,
            "distribution": dist,
            "seed": args.seed,
            "queries": args.queries,
            "tidal": args.tidal,
            "kernel": args.kernel,
            "softening": args.softening if args.kernel != "No" else 0,
            "mixed": args.mixed,
            "boundary": scope,
        }
        options = {"method": "direct", "threads": max(args.threads)}
        if scope == "periodic":
            options.update(method="ewald", box_size=1.0, tolerance=1e-13)
        if args.reference_summation == "compensated":
            options["summation"] = "compensated"
        ref = worker(dict(**base, options=options, full=False, repeats=0, reference=True))
        for method in methods:
            limit = args.full_limit
            if method == "direct":
                limit = min(limit, args.direct_limit)
            if method in EWALD:
                limit = min(limit, args.ewald_limit)
            for config, layout in itertools.product(configurations(args, method), args.layouts):
                spec = dict(**base, layout=layout, options=config, full=n <= limit, repeats=args.repeats)
                print("Measuring", dist, n, layout, config, file=sys.stderr, flush=True)
                result = worker(spec)
                result["query_error"] = error(result.pop("values"), ref["values"])
                if "self_values" in result:
                    result["self_error"] = error(result.pop("self_values"), ref["self_values"])
                # PM has its own effective force kernel. Its departure from
                # point gravity includes the resolution and assignment bias.
                spec["force_model"] = "mesh" if method == "pm" else "particle"
                yield dict(**spec, **result, reference=options)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000])
    parser.add_argument(
        "--distribution", nargs="+", choices=["uniform", "clustered", "zoom", "lattice"], default=["uniform"]
    )
    parser.add_argument(
        "--methods", nargs="+", choices=_METHODS, default=["direct", "tree", "fmm", "ewald", "p3m", "treepm", "fmmpm"]
    )
    parser.add_argument("--orders", nargs="+", type=int, default=[5])
    parser.add_argument("--theta", nargs="+", type=float, default=[0.5])
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=["input", "columns", "morton"],
        default=["input"],
        help="Measure original rows, contiguous coordinate columns or a stable Z-order permutation",
    )
    parser.add_argument(
        "--reference-summation",
        choices=["standard", "compensated"],
        default="standard",
        help="Use compensated only for small high-contrast reference cases",
    )
    parser.add_argument("--fft-workers", type=int, help="Override the FFT worker count for each mesh solver")
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument(
        "--target-capacity",
        type=int,
        nargs="+",
        default=[None],
        help="FMM receiver leaf capacities for external batches",
    )
    parser.add_argument("--threads", nargs="+", type=int, default=[1])
    parser.add_argument("--mesh", nargs="+", type=int, default=[64])
    parser.add_argument("--assignment", choices=["ngp", "cic", "tsc", "pcs"], default="pcs")
    parser.add_argument("--interlace", action="store_true")
    parser.add_argument(
        "--refinement",
        type=float,
        nargs=5,
        metavar=("X", "Y", "Z", "WIDTH", "N"),
        help="Also benchmark P³M with a local patch",
    )
    parser.add_argument("--tolerance", type=float, help="Screening tolerance for lattice and split methods")
    parser.add_argument("--scales", nargs="+", type=float, default=[None], help="Gaussian split lengths in a unit box")
    parser.add_argument("--block-size", type=int, help="Target rows per solver call, including self queries")
    parser.add_argument("--cutoff", type=float, help="Short-range cutoff for mesh splits only")
    parser.add_argument("--error-policy", choices=["local", "bounded"], default="local")
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--kernel", choices=["No", "Spline", "Plummer"], default="Spline")
    parser.add_argument("--softening", type=float, default=0.002)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--tidal", action="store_true")
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full-limit", type=int, default=100000)
    parser.add_argument("--direct-limit", type=int, default=10000)
    parser.add_argument("--ewald-limit", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=58924)
    parser.add_argument("--output", type=Path, help="Write new JSON Lines output, one complete solver run per line.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser


def main():
    parser = _arguments()
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(measure(json.load(sys.stdin)), allow_nan=False))
        return
    if min(*args.sizes, *args.threads, *args.mesh, args.queries, args.repeats, args.capacity) < 1:
        parser.error("Sizes, thread counts and repetitions must be positive.")
    if not all(math.isfinite(x) and x >= 0 for x in (*args.theta, args.rtol, args.atol, args.softening)):
        parser.error("Tolerances, opening angles and lengths must be finite and nonnegative.")
    if any(x is not None and (not math.isfinite(x) or x <= 0) for x in (*args.scales, args.cutoff)):
        parser.error("Split lengths and cutoff radii must be positive and finite.")
    if args.refinement and (not all(math.isfinite(x) for x in args.refinement) or not args.refinement[-1].is_integer()):
        parser.error("Refinement needs finite coordinates, width and an integer grid size.")
    if args.kernel != "No" and "pm" in args.methods:
        parser.error("Use --kernel No to include PM. Mesh-only results have a separate force model.")
    if args.mixed and (args.kernel == "No" or (args.kernel == "Plummer" and set(args.methods).intersection(HYBRID))):
        parser.error("Choose a compatible mixed softening law and solver family.")
    if any(n is not None and n < 1 for n in args.target_capacity):
        parser.error("Receiver leaf capacities must be positive.")
    if args.fft_workers is not None and args.fft_workers < 1:
        parser.error("FFT worker count must be positive.")
    if args.error_policy == "bounded" and not (args.rtol or args.atol):
        parser.error("Bounded acceptance needs --atol or --rtol.")
    stream = args.output.open("x", encoding="utf-8") if args.output else sys.stdout
    try:
        for row in cases(args):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
