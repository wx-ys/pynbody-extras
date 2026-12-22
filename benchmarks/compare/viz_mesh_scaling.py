"""Measure a periodic mesh in a fresh process for each run and verify the numerical result."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter


def peak_mib():
    """Read the process high-water mark, including native allocations and imports."""
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (2**20 if sys.platform == "darwin" else 1024)

    import ctypes as ct
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class Counters(ct.Structure):
        # PROCESS_MEMORY_COUNTERS contains eight SIZE_T fields after two DWORDs.
        _fields_ = [("cb", DWORD), ("faults", DWORD), ("peak", ct.c_size_t), ("other", ct.c_size_t * 7)]

    current = ct.WinDLL("kernel32", use_last_error=True).GetCurrentProcess
    current.argtypes, current.restype = [], HANDLE
    info = ct.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    info.argtypes, info.restype = [HANDLE, ct.POINTER(Counters), DWORD], BOOL
    data = Counters(ct.sizeof(Counters))
    if not info(current(), ct.byref(data), data.cb):
        raise ct.WinError(ct.get_last_error())
    return data.peak / 2**20


def inputs(case, sites, queries):
    """Reproduce the last thin-box periodic line from the original geometry sweep."""
    import numpy as np

    rng = np.random.default_rng(13880)
    if case != "collinear":
        return np.ones(3), rng.random((sites, 3)), rng.random((queries, 3))
    for lengths in ([1.0, 1, 1], [1.0, 2, 10], [0.01, 1, 2]):
        side = np.asarray(lengths)
        for count in (2, 3, 6, 13, 70, 201):
            for finite in (True, False):
                for dim in (1, 2, 3):
                    xyz = rng.random((count, 3)) * side
                    xyz[:, dim:] = 0.5 * side[dim:]
                    points = rng.random((16, 3)) * side
                    if side[0] == 0.01 and count == 201 and not finite and dim == 1:
                        return side, xyz, points[:queries]
    raise AssertionError("Missing the 201-site line in the geometry sweep.")


def measure(args):
    """Time the interpolator build and one sample call after constructing the measured source."""
    sys.path.insert(0, str(args.source))
    import numpy as np
    import scipy

    import pynbodyext
    from pynbodyext import _native, viz

    package = args.source / "pynbodyext"
    for module in (pynbodyext, _native, viz):
        if not Path(module.__file__).resolve().is_relative_to(package):
            raise RuntimeError(f"Expected {module.__name__} under {package}, found {module.__file__}")
    if args.case == "dtfe":
        if not hasattr(_native, "DelaunayLocator"):
            raise RuntimeError("Rebuild the selected checkout with the DTFE locator.")
    elif not hasattr(_native.VoronoiIndex, "sibson_weights"):
        raise RuntimeError("Rebuild the selected checkout with Sibson interpolation.")
    side, sites, points = inputs(args.case, args.sites, args.queries)
    field = np.ones(len(sites)) if args.case == "collinear" else np.random.default_rng(739).uniform(1, 10, len(sites))
    source = viz.VoronoiVolume(sites, boxsize=side, values=field)
    kwargs = (
        {"method": "dtfe", "mass": "values"}
        if args.case == "dtfe"
        else {"method": "natural_neighbor", "field": "values"}
    )
    before = peak_mib()
    start = perf_counter()
    model = viz.interpolate(source, **kwargs)
    build_ms = (perf_counter() - start) * 1000
    build_peak = peak_mib()
    start = perf_counter()
    values = np.asarray(model.sample(points))
    sample_ms = (perf_counter() - start) * 1000
    result = {
        "before_build_peak_mib": before,
        "build_peak_mib": build_peak,
        "sample_peak_mib": peak_mib(),
        "build_ms": build_ms,
        "sample_ms": sample_ms,
        "sample_mean": float(values.mean()),
    }
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite samples on a periodic mesh.")
    if args.case == "dtfe":
        volumes = np.asarray(model.site_volumes)
        result["volume_relerr"] = float(volumes.sum() / side.prod() - 1)
        result["mass_relerr"] = float(np.asarray(model.site_values) @ volumes / field.sum() - 1)
        np.testing.assert_allclose([result["volume_relerr"], result["mass_relerr"]], 0, atol=1e-11)
    if args.case == "collinear":
        # One slow call also checks the sum of the weights by interpolating unity.
        result["partition_error"] = float(np.max(abs(values - 1)))
        np.testing.assert_allclose(values, 1, rtol=1e-11, atol=0)
    else:
        shifted = np.asarray(model.sample(points[:8] + side * [1, -2, 3]))
        result["periodic_relerr"] = float(np.max(abs(shifted / values[:8] - 1)))
        np.testing.assert_allclose(shifted, values[:8], rtol=1e-9, atol=0)
    return {
        "package": pynbodyext.__file__,
        "native": _native.__file__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "metrics": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("dtfe", "sibson", "collinear"), required=True)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="Checkout containing the built extension.")
    parser.add_argument("--sites", type=int, help="Default 1024, fixed at 201 for collinear.")
    parser.add_argument("--queries", type=int, help="Default 8192 for dtfe, 128 for sibson, 1 for collinear (max 16).")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source = args.source.resolve()
    if args.sites is None:
        args.sites = 201 if args.case == "collinear" else 1024
    if args.queries is None:
        args.queries = {"dtfe": 8192, "sibson": 128, "collinear": 1}[args.case]
    if min(args.sites, args.queries, args.threads, args.repeats) < 1:
        parser.error("Counts must be positive.")
    if args.case == "collinear" and (args.sites != 201 or args.queries > 16):
        parser.error("The collinear sweep uses 201 sites and up to 16 queries.")
    if args.worker:
        print(json.dumps(measure(args), allow_nan=False))
        return
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE", MPLBACKEND="Agg")
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
    runs = []
    for _ in range(args.repeats):
        worker = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, check=True)
        record = json.loads(worker.stdout)
        runs.append(record.pop("metrics"))
    medians = {key: median(row[key] for row in runs) for key in runs[0]}
    report = dict(case=args.case, sites=args.sites, queries=args.queries, threads=args.threads, **record)
    print(json.dumps(dict(**report, median=medians, runs=runs), allow_nan=False))


if __name__ == "__main__":
    main()
