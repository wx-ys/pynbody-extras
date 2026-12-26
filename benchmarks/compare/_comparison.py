"""Run a measurement suite on one checkout and compare its outputs with a saved run."""

import argparse
import gc
import tracemalloc
from time import perf_counter
import os
import sys
from pathlib import Path


def run_comparison(description, run, kernels, *, exact_prefixes=()):
    """Select the checkout and thread count before loading numerical libraries."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="Checkout to measure.")
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/gadget1.snap"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--save", type=Path, help="Save timings, numerical outputs and units in an NPZ file.")
    parser.add_argument("--compare", type=Path, help="Check outputs and report speedups against a saved NPZ file.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")

    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    load_source(args.source, kernels)
    import numpy as np

    metrics, outputs = run(args.snapshot, args.repeats)
    if args.compare:
        with np.load(args.compare, allow_pickle=False) as ref:
            missing = set(ref.files) - outputs.keys() - metrics.keys()
            if missing:
                raise AssertionError(f"Missing benchmark outputs: {sorted(missing)}")
            for key, value in outputs.items():
                if np.shape(value) != ref[key].shape:
                    raise AssertionError(f"{key}: shape changed from {ref[key].shape} to {np.shape(value)}")
                if np.asarray(value).dtype.kind == "f" and not key.startswith(exact_prefixes):
                    np.testing.assert_allclose(value, ref[key], rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=key)
                else:
                    np.testing.assert_array_equal(value, ref[key], err_msg=key)
            for key, samples in metrics.items():
                if key.startswith("ms_"):
                    before, after = np.median(ref[key]), np.median(samples)
                    print(f"{key[3:]:30} {before:9.3f} -> {after:9.3f} ms   {before / after:7.2f}x")
    if args.save:
        np.savez(args.save, **outputs, **metrics)


def load_source(source: Path, kernels: tuple[str, ...], *, threads=None) -> None:
    """Report which checkout and native routines will be measured."""
    if threads is not None:
        os.environ.update(OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[key] = "1"
    import numpy as np
    import pynbody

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


def timer(timings, repeats):
    """Warm, time, then trace one separate allocation sample."""
    import numpy as np

    def measure(name, call):
        call()
        times = []
        for _ in range(repeats):
            t = perf_counter()
            value = call()
            times.append(1000 * (perf_counter() - t))
            del value
        gc.collect()
        tracemalloc.start()
        try:
            value = call()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        timings["ms_" + name] = np.array(times)
        timings["bytes_" + name] = peak
        print(f"{name:24} {np.median(times):10.3f} ms   traced peak {peak / 2**20:7.2f} MiB", flush=True)
        return value

    return measure
