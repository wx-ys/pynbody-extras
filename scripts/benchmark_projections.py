"""Compare public projection calls in separate source trees. See docs/work/FEAT-0046."""

import argparse
import gc
import tracemalloc
from pathlib import Path
from time import perf_counter

# Set single-thread defaults before importing NumPy or pynbody.
from benchmark_particle_kernels import load_source


def run(snapshot: Path, repeats: int) -> tuple[dict, dict]:
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties.grid_rays import off_axis_projection
    from pynbodyext.properties.lightcone import lightcone_projection
    from pynbodyext.properties.ppv import PPVCube

    metrics, outputs = {}, {}

    def measure(name, call, keys):
        call()  # Warm imports, compiled paths and lazy snapshot fields.
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = call()
            times.append((perf_counter() - start) * 1000)
            del result
        gc.collect()
        tracemalloc.start()
        try:
            result = call()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        metrics["ms_" + name] = np.array(times)
        metrics["bytes_" + name] = peak
        print(f"{name:24} {np.median(times):9.3f} ms   traced peak {peak / 2**20:6.2f} MiB", flush=True)
        for key in keys:
            value = result[key]
            outputs[name + "_" + key] = np.asarray(value)
            outputs[name + "_" + key + "_unit"] = np.asarray(str(value.units))

    rng = np.random.default_rng(20261220)
    values = rng.lognormal(size=(64, 64, 64)).astype(np.float32)
    edges = (np.linspace(0, 1, 65) ** 1.2,) * 3
    grid = {"axes": tuple("zxy"), "edges": edges, "values": SimArray(values, "K")}
    maps = (
        "geometric_length",
        "valid_length",
        "coverage",
        "integral",
        "weight_integral",
        "mean",
        "variance",
        "maximum",
        "peak_depth",
    )
    measure("grid", lambda: off_axis_projection(grid, [0.5] * 3, [1, 2, 3], 0.8, 1.4, 64), maps)
    grid["values"][::9, :, ::3] = np.nan
    periodic = dict(grid, periodic=True, mass=SimArray(rng.random(values.shape), "Msol"))
    measure(
        "periodic", lambda: off_axis_projection(periodic, [0.5] * 3, [1, 2, 3], 0.8, 2.4, 64, weight_field="mass"), maps
    )
    shell = dict(periodic, edges=tuple(e * 1e6 for e in edges))
    measure(
        "lightcone",
        lambda: lightcone_projection(
            {9: shell, 8: shell},
            {9: 0.25, 8: 0.75},
            1.0,
            cosmology={"omegaM0": 0.0, "omegaL0": 1.0, "h": 0.7},
            normal=[1, 2, 3],
            fov=30.0,
            resolution=32,
            coordinates="comoving",
            path="proper",
        ),
        (
            "shell_geometric_length",
            "shell_valid_length",
            "shell_coverage",
            "shell_integral",
            "valid_length",
            "coverage",
            "integral",
        ),
    )

    snap = pynbody.load(str(snapshot))
    for field in ("pos", "vel", "mass"):
        snap[field]
    bins = Bin1D("x", -10, 10, 64) @ Bin1D("y", -10, 10, 64)
    print("snapshot particles", len(snap), "in grid", int(np.sum(bins(snap)["count"])))
    for name, width in (("ppv_sharp", 0.0), ("ppv_gaussian", 20.0)):
        cube = PPVCube(bins, np.linspace(-400, 400, 129), instrumental_sigma=width)
        measure(name, lambda cube=cube: cube(snap), ("cube", "velocity_edges", "instrumental_sigma"))
    return metrics, outputs


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/gadget1.snap"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    load_source(args.source, ("grid_projection", "ppv_broaden"))
    metrics, outputs = run(args.snapshot, args.repeats)
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as ref:
            for key, value in outputs.items():
                if value.dtype.kind == "f" and not key.startswith("ppv_"):
                    np.testing.assert_allclose(value, ref[key], rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=key)
                else:
                    np.testing.assert_array_equal(value, ref[key], err_msg=key)
            for key, samples in metrics.items():
                if key.startswith("ms_"):
                    before, after = np.median(ref[key]), np.median(samples)
                    print(f"{key[3:]:24} {before:9.3f} -> {after:9.3f} ms   {before / after:7.2f}x")
    if args.save:
        np.savez(args.save, **outputs, **metrics)


if __name__ == "__main__":
    main()
