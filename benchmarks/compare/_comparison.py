"""Run a measurement suite on one checkout and compare its outputs with a saved run."""

import argparse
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
            for key, value in outputs.items():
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


def load_source(source: Path, kernels: tuple[str, ...]) -> None:
    """Report which checkout and native routines will be measured."""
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
