"""Compare NumPy and fused C++ import of masked float32 grids in physical units."""

import os
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source


def measure(label, data, repeats):
    """Alternate the public paths and verify values and masks after every pair."""
    import numpy as np

    from pynbodyext.calculate import VolumeData
    from pynbodyext.calculate.bins import _viz_arrays

    mask = np.asarray(data) > 1.5
    edges = tuple(np.arange(n + 1.0) for n in data.shape)
    native = _viz_arrays._native_array
    if native(np.asarray(data), mask, 0.001) is None:
        raise RuntimeError("Rebuild the native extension with viz_array before benchmarking.")

    def reference(*args):
        return None

    times = {reference: [], native: []}
    results = {}
    for i in range(repeats + 2):
        for mode in (reference, native) if i % 2 == 0 else (native, reference):
            with patch.object(_viz_arrays, "_native_array", mode):
                start = perf_counter()
                values = np.asarray(VolumeData.from_arrays(data, edges=edges, mask=mask, units="kpc")["values"])
                elapsed = 1000 * (perf_counter() - start)
            if i >= 2:
                times[mode].append(elapsed)
            results[mode] = values
        np.testing.assert_array_equal(results[reference], results[native])
    before, after = median(times[reference]), median(times[native])
    print(f"{label:12} {data.shape}  NumPy {before:8.3f} ms  C++ {after:8.3f} ms  {before / after:5.2f}x")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    load_source(Path.cwd(), ("viz_array",))
    print(f"OMP_NUM_THREADS={args.threads}  repeats={args.repeats}")
    import numpy as np
    from pynbody.array import SimArray

    rng = np.random.default_rng(42)
    contiguous = SimArray(rng.standard_normal((128, 128, 128), dtype=np.float32), "pc")
    strided = SimArray(rng.standard_normal((128, 192, 256), dtype=np.float32), "pc")[::-1, :, ::2]
    measure("Contiguous", contiguous, args.repeats)
    measure("Strided", strided, args.repeats)


if __name__ == "__main__":
    main()
