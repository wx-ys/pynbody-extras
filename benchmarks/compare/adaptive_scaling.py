"""Profile adaptive projection, native gravity, splines, force calls and orbits.

Use python -m benchmarks.compare.adaptive_scaling with one BLAS worker.
Each source count runs in a fresh process. Costs include returned arrays.
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy
from scipy.special import eval_gegenbauer

from benchmarks.compare.potential_controls import sphere, spherical_field
from pynbodyext.analysis.potential import PotentialModel, _particle_solver
from pynbodyext.kernels import _cylindrical, _scf
from pynbodyext.kernels.field_diagnostics import residuals
from pynbodyext.kernels.orbit_units import GRAVITY
from pynbodyext.properties import fit_adaptive_potential


def _rss():
    if sys.platform == "win32":
        from benchmarks.compare.windows_peak import peak

        return peak()
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def _time(call, repeat, loops=1, *, warm=True):
    if warm:
        call()
    measurements = []
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(loops):
            call()
        measurements.append((time.perf_counter() - start) / loops)
    return float(np.median(measurements))


def _allocation(call):
    gc.collect()
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _summary(points, f, truth):
    stats = residuals(points, *f, *truth[:2], 0.0)
    return {k: stats[k]["p95"] for k in ("force", "tangential", "absolute", "potential")}


def _queries(model, points, repeats):
    field = model._field("native")
    slow = model._field("numpy")
    public = model.compile()
    result = {
        "compile": _time(model.compile, repeats, 20),
        "single_recompile": _time(lambda: model.evaluate(points[0]), repeats, 20),
        "single_public": _time(lambda: public(points[0]), repeats, 200),
    }
    # Internal compiled calls isolate arithmetic from units and checked public I/O.
    for size, loops in ((1, 300), (1024, 10), (16384, 2)):
        block = points[:size]
        result[f"public_{size}"] = _time(lambda block=block: public(block), repeats, loops)
        result[f"native_{size}"] = _time(lambda block=block: field(block), repeats, loops)
        result[f"numpy_{size}"] = _time(lambda block=block: slow(block), repeats, max(1, loops // 30))
    q = points[:1024]
    result["native_vs_numpy"] = _summary(q, field(q), slow(q))
    result["force_peak_traced_bytes"] = _allocation(lambda: public(points))
    # Same ensemble and output interval for both representations. Includes
    # model preparation, all force calls, output arrays and invariant checks.
    angle = np.arange(256) * 2 * np.pi / 256
    initial = np.column_stack((0.8 * np.cos(angle), 0.8 * np.sin(angle), 0.02 * np.cos(2 * angle)))
    velocity = np.cross([0.0, 0.0, 130.0], initial)
    for count in (1, 64, 256):

        def orbit(count=count):
            return model.integrate(initial[:count], velocity[:count], dt=0.05, steps=256, stride=4)

        result[f"leapfrog_{count}"] = _time(orbit, repeats)
        result[f"drift_{count}"] = float(np.max(orbit().max_relative_error))
    return result


def _basis_times(x, nrepeat):
    block = x[:8192]
    t, u, _ = _scf._coordinates(block, 1.0, True)
    xi = 1 - 2 * t**2
    n = np.arange(33)[:, None]

    def solid():
        for _ in _scf._solid(u, 4):
            pass

    return {
        "block": len(t),
        "radial_32": _time(lambda: _scf.radial_sequence(xi, 5.0, 32), nrepeat, 10),
        "gegenbauer_32": _time(lambda: eval_gegenbauer(n, 5.0, xi), nrepeat),
        "angular_4": _time(solid, nrepeat, 10),
    }


def _build_tree(setup, repeats):
    """Time construction separately from source validation and retain the final solver."""
    tree_times = []
    for _ in range(repeats):
        solver = setup()
        start = time.perf_counter()
        _ = solver.tree
        tree_times.append(time.perf_counter() - start)
    return solver, float(np.median(tree_times))


def profile(n, repeats, threads):
    x, m = sphere(n, "plummer", seed=301)
    rng = np.random.default_rng(92)
    q = rng.uniform([-1.75, -1.75, -0.75], [1.75, 1.75, 0.75], size=(16384, 3))
    baseline = _rss()
    result = {
        "n": n,
        "threads": threads,
        "repeats": repeats,
        "rss_before": baseline,
        "input_bytes": x.nbytes + m.nbytes,
        "blocks": _basis_times(x, repeats),
    }
    stages = result["stages"] = {}
    levels = ((0, 0), (4, 2), (8, 4))

    def independent():
        return [_scf.project(x, m, 1.0, i, j, "none", "plummer") for i, j in levels]

    def project():
        return _scf.project_statistics(x, m, 1.0, 8, 4, "plummer")

    projection = project()

    def reuse():
        return [_scf.truncate(projection, i, j, "none", 0.0, ())[0] for i, j in levels]

    stages["legacy_three"] = _time(independent, repeats, warm=False)
    stages["projection"] = _time(project, repeats, warm=False)
    stages["truncate_three"] = _time(reuse, repeats, 30)
    result["projection_peak_traced_bytes"] = _allocation(project)
    result["coefficient_max_relative_norm"] = max(
        float(np.linalg.norm(a - b) / np.linalg.norm(a)) for a, b in zip(independent(), reuse(), strict=True)
    )
    basis = {
        "kind": "scf",
        "basis": "plummer",
        "scale_radius": 1.0,
        "symmetry": "none",
        "mass": float(m.sum()),
        "count": n,
        "coefficients": projection["raw"],
    }
    model = PotentialModel(gravity=GRAVITY, components=(basis,))
    result["scf"] = _queries(model, q, repeats)
    holdout = q[256:512]
    truth = spherical_field(holdout, "plummer")
    result["scf"]["smooth"] = _summary(holdout, model._field()(holdout), truth)

    def compare():
        return fit_adaptive_potential(
            x,
            m,
            goal="smooth",
            targets=q[:256],
            reference=lambda p: spherical_field(p, "plummer"),
            candidates=[{"basis": "plummer", "scale_radius": 1.0, "nmax": i, "lmax": j} for i, j in levels],
        )

    stages["adaptive_three"] = _time(compare, repeats, warm=False)
    best = compare()
    result["adaptive"] = {
        "search": best.quality["search"],
        "selected": best.quality["selected"],
        "smooth": _summary(holdout, best._field()(holdout), truth),
    }

    r = np.linspace(0.0, 3.0, 9)
    z = np.linspace(-1.0, 1.0, 9)
    nphi, order, eps, theta = 8, 2, 0.22, 0.5

    def setup():
        return _particle_solver(x, m, eps, "plummer")

    stages["source_copy"] = _time(setup, repeats)
    solver, stages["tree_build"] = _build_tree(setup, repeats)

    def sample(angle):
        return _cylindrical.sample(solver, r, z, nphi, angle, threads)

    stages["direct_grid"] = _time(lambda: sample(0.0), repeats, warm=False)
    stages["tree_grid"] = _time(lambda: sample(theta), repeats)
    vals = sample(theta)
    stages["fft"] = _time(lambda: _cylindrical.modes(vals, order), repeats, 50)
    modes = _cylindrical.modes(vals, order)
    stages["spline"] = _time(lambda: _cylindrical.cylindrical_field(r, z, modes, "numpy"), repeats, 20)
    table = {
        "kind": "cylindrical",
        "radii": r,
        "heights": z,
        "coefficients": modes,
        "nphi": nphi,
        "mass": float(m.sum()),
        "count": n,
        "theta": theta,
        "softening": eps,
        "kernel": "plummer",
    }
    grid = PotentialModel(gravity=GRAVITY, components=(table,))
    result["grid"] = _queries(grid, q, repeats)
    direct = (
        GRAVITY * solver.direct_potentials(q[:256], threads=threads),
        GRAVITY * solver.direct_accelerations(q[:256], threads=threads),
    )
    tree = (
        GRAVITY * solver.tree_potentials(q[:256], theta=theta, threads=threads),
        GRAVITY * solver.tree_accelerations(q[:256], theta=theta, threads=threads),
    )
    result["tree_vs_direct"] = _summary(q[:256], tree, direct)
    result["spline_vs_direct"] = _summary(q[:256], grid._field()(q[:256]), direct)
    result["peak_process_bytes"] = _rss()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--source-counts", nargs="+", type=int, default=[10000, 100000, 1000000])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.repeat, args.threads, *args.source_counts) < 1:
        parser.error("Use positive sample sizes, repeats and thread counts.")
    if args.worker:
        print(json.dumps(profile(args.worker, args.repeat, args.threads), allow_nan=False))
        return
    if not args.output:
        parser.error("Supply --output path.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS=str(args.threads),
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        BLIS_NUM_THREADS="1",
    )
    result = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "times": "seconds",
        "runs": [],
    }
    for n in args.source_counts:
        print(f"Profiling {n} sources", flush=True)
        command = [
            sys.executable,
            "-m",
            "benchmarks.compare.adaptive_scaling",
            "--worker",
            str(n),
            "--repeat",
            str(args.repeat),
            "--threads",
            str(args.threads),
        ]
        row = subprocess.check_output(command, text=True, env=env)
        result["runs"].append(json.loads(row.strip().splitlines()[-1]))
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
