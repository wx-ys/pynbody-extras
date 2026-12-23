"""Time physical volume and linear image operations with their C++ kernels on and off."""

import os
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source

KERNELS = ("volume_smooth", "volume_gradient", "multiband_compare", "multiband_rgb")


def workloads():
    """Generate repeatable non-square, strided bands and a partially missing physical grid."""
    import numpy as np
    from pynbody.array import SimArray

    from pynbodyext.calculate import VolumeData
    from pynbodyext.calculate.bins import _volume_ops
    from pynbodyext.plot.image import ImageData
    from pynbodyext.imaging.volume import MultibandImage, transfer

    rng = np.random.default_rng(42)
    values = rng.random((128, 96, 80))
    values[::16, ::4, :] = np.nan
    grid = VolumeData(
        axes=("z", "y", "x"),
        edges=tuple(SimArray(np.arange(n + 1) * 0.25, "kpc") for n in values.shape),
        values=SimArray(values, "K"),
        periodic=False,
        include_rightmost=(True,) * 3,
    )
    yield _volume_ops, "volume_smooth", "Gaussian", lambda: grid.smooth("300 pc")["values"]
    yield _volume_ops, "volume_gradient", "Derivative", lambda: grid.gradient("x")["values"]
    data = rng.random((768, 1024, 3))
    data[::9, ::4, 0] = np.nan
    bands = MultibandImage({name: ImageData(data[:, :, i]) for i, name in enumerate("irg")})
    yield transfer, "multiband_compare", "Ratio", lambda: bands.ratio("i", "r").data
    yield transfer, "multiband_compare", "Colour", lambda: bands.color("i", "r").data
    yield transfer, "multiband_rgb", "RGB asinh", lambda: bands.to_rgb(white=0.85, softening=0.03)


def measure(module, key, label, run, repeats):
    """Alternate execution order and compare every result, including missing pixels."""
    import numpy as np

    lookup = module._volume_kernel
    used = False

    def reference(name):
        return None if name == key else lookup(name)

    def probe(name):
        if name != key:
            return lookup(name)

        def record(*args):
            nonlocal used
            out = lookup(name)(*args)
            used = out is not None
            return out

        return record

    with patch.object(module, "_volume_kernel", reference):
        expected = np.asarray(run())
    with patch.object(module, "_volume_kernel", probe):
        np.testing.assert_allclose(np.asarray(run()), expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    if not used:
        raise RuntimeError(f"Native kernel {key} did not run.")
    times = {reference: [], lookup: []}
    error = 0.0
    for i in range(repeats):
        for mode in (reference, lookup) if i % 2 == 0 else (lookup, reference):
            with patch.object(module, "_volume_kernel", mode):
                start = perf_counter()
                result = np.asarray(run())
                times[mode].append(1000 * (perf_counter() - start))
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12, equal_nan=True)
            error = max(error, float(np.nanmax(np.abs(result - expected))))
            del result
    before, after = median(times[reference]), median(times[lookup])
    print(
        f"{label:12} off {before:8.3f} ms  on {after:8.3f} ms  {before / after:5.2f}x  max abs {error:.3e}", flush=True
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_DYNAMIC"] = "FALSE"
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    load_source(Path.cwd(), KERNELS)
    print(f"OMP_NUM_THREADS={args.threads}  repeats={args.repeats}")
    for module, key, label, run in workloads():
        measure(module, key, label, run, args.repeats)


if __name__ == "__main__":
    main()
