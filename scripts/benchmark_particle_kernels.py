"""Compare two source trees on the same input. See docs/work/FEAT-0045 for commands."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pynbody
from pynbody.array import SimArray


def load_source(source: Path, kernels: tuple[str, ...] = ("bin_percentile", "ellipsoid_indices")) -> None:
    sys.path.insert(0, str(source.resolve()))
    import pynbodyext

    if not Path(pynbodyext.__file__).resolve().is_relative_to(source.resolve()):
        raise RuntimeError(f"Wrong source tree: {pynbodyext.__file__}")
    print(pynbodyext.__file__, sys.version.split()[0], np.__version__, pynbody.__version__)
    try:
        from pynbodyext import _native
    except ImportError as exc:
        print("No local native extension", exc)
    else:
        for name in kernels:
            print(name, "available" if callable(getattr(_native, name, None)) else "unavailable")


def run(snapshot: Path, repeats: int) -> tuple[dict, dict]:
    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties import shape, turbulence

    timings, outputs = {}, {}

    def measure(name, function, prepare=lambda: None):
        samples = []
        for _ in range(repeats + 1):
            arg = prepare()
            start = perf_counter()
            result = function(arg)
            samples.append((perf_counter() - start) * 1000)
        timings[name] = np.array(samples[1:])
        print(f"{name:30} {np.median(timings[name]):9.3f} ms", flush=True)
        return result

    def record(key, value):
        outputs[key] = np.asarray(value)
        outputs[key + "_unit"] = np.asarray(str(getattr(value, "units", None)))

    snap = pynbody.load(str(snapshot))
    for field in ("pos", "vel", "mass"):
        snap[field]
    grid = Bin1D("x", -10, 10, 128) @ Bin1D("y", -10, 10, 128)

    def build():
        return grid(snap)

    for weight in (None, "mass"):
        name = "p50" if weight is None else "weighted_p50"

        def query(bins, weight=weight):
            return bins.stat("vz", "p50", weight=weight) if weight else bins["vz.p50"]

        # Fresh grid for every call. The first timing excludes grid construction.
        record(name, measure(name, query, build))
        record(name + "_with_grid", measure(name + "_with_grid", lambda _: query(build())))

    rng = np.random.default_rng(123)
    gas = pynbody.new(gas=20_000)
    gas["pos"] = SimArray(rng.random((len(gas), 3)), "kpc")
    gas["vel"] = SimArray(rng.normal(size=(len(gas), 3)), "km s^-1")
    edges = np.linspace(0, 0.06, 13)
    xyz = np.asarray(gas["pos"], dtype=float)
    for box in (None, 1.0):
        tag = "isolated" if box is None else "periodic"
        calc = turbulence.VelocityStructureFunction(edges, box_size=box)
        # Candidate counts can differ. Only the final filtered pair counts must agree.
        measure(
            "neighbors_" + tag, lambda _, box=box: sum(len(row[0]) for row in turbulence._pairs(xyz, box, edges[-1]))
        )
        result = measure("structure_" + tag, lambda _, calc=calc: calc(gas))
        for key in ("count", "total", "longitudinal", "transverse", "separation_edges"):
            record(tag + "_" + key, result[key])

    rng = np.random.default_rng(20261220)
    stars = pynbody.new(star=50_000)
    stars["pos"] = SimArray(rng.normal(size=(len(stars), 3)) * [1.0, 0.75, 0.5], "kpc")
    stars["mass"] = SimArray(np.ones(len(stars)), "Msol")
    radii = Bin1D("r", edges=[0, 1, 1.5, 2, 2.5, 3, 4])
    for shell in ("major", "volume"):
        fit = shape.EllipsoidProfile(radii, shell=shell, max_iterations=25)
        result = measure("ellipsoid_" + shell, lambda _, fit=fit: fit(stars))
        print("iterations", result["iterations"], "converged", result["converged"])
        for key in ("count", "converged", "iterations", "axes", "b_over_a", "c_over_a", "r_min", "r_max"):
            record(shell + "_" + key, result[key])

    # One spherical starting iteration isolates membership selection. The
    # min_particles threshold prevents the SVD from contributing to this timing.
    params = SimpleNamespace(bins=radii(stars), shell="major", max_iterations=1, min_particles=len(stars) + 1)
    xyz, mass = np.asarray(stars["pos"]), np.asarray(stars["mass"])
    state = {"count": np.zeros(6, dtype=int), "iterations": np.zeros(6, dtype=int)}
    measure("shell_selection", lambda _: shape._fit_shell(xyz, mass, 2, params, state))
    record("shell_count", state["count"])
    return timings, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/gadget1.snap"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--save", type=Path, help="Write .npz reference timings, numeric outputs and units.")
    parser.add_argument("--compare", type=Path, help="Validate outputs and report median speedups against a reference.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    load_source(args.source)
    timings, outputs = run(args.snapshot, args.repeats)
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as ref:
            for key, value in outputs.items():
                if value.dtype.kind == "f":
                    np.testing.assert_allclose(value, ref[key], rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=key)
                else:
                    np.testing.assert_array_equal(value, ref[key], err_msg=key)
            for name, ms in timings.items():
                before = np.median(ref["ms_" + name])
                print(f"{name:30} {before:9.3f} -> {np.median(ms):9.3f} ms   {before / np.median(ms):7.2f}x")
    if args.save:
        np.savez(args.save, **outputs, **{"ms_" + key: value for key, value in timings.items()})


if __name__ == "__main__":
    main()
