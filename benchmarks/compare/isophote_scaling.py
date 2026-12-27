"""Measure public isophote fits at different per-call thread limits.

Run from the root of a built checkout with
`uv run --no-sync python benchmarks/compare/isophote_scaling.py --size 1024`.
Use the same OpenMP runtime settings across runs. Zero selects the automatic
policy. Timings include the returned profile, all errors, apertures and samples.
"""

import os
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter_ns

from _comparison import load_source


def compare(image, options, limits, repeats):
    import numpy as np

    reference = image.fit_isophotes(**options, threads=1)
    times = {limit: [] for limit in limits}
    for limit in limits:
        profile = image.fit_isophotes(**options, threads=limit)
        assert reference.keys() == profile.keys()
        for field in reference.keys():
            np.testing.assert_array_equal(reference[field], profile[field], err_msg=field)
        for left, right in zip(reference, profile, strict=True):
            np.testing.assert_array_equal(left.sampled_coordinates(), right.sampled_coordinates())

    # Rotate the first call so the serial measurement does not always go first.
    for repeat in range(repeats):
        start = repeat % len(limits)
        for limit in limits[start:] + limits[:start]:
            t0 = perf_counter_ns()
            result = image.fit_isophotes(**options, threads=limit)
            times[limit].append((perf_counter_ns() - t0) / 1e6)
            del result

    print(f"{reference.valid.sum()}/{len(reference)} usable rings, {reference.n_iter.sum()} iterations")
    print(" threads      median ms       p25 ms       p75 ms    vs serial")
    for limit, values in times.items():
        q1, median, q3 = np.percentile(values, (25, 50, 75))
        label = str(limit) if limit else "auto"
        print(f"{label:>8} {median:14.3f} {q1:12.3f} {q3:12.3f} {np.median(times[1]) / median:11.2f}x")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--radii", type=int, default=48)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 0])
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.size < 32 or min(args.radii, args.repeats) < 1 or min(args.threads) < 0:
        parser.error("Choose size >= 32, positive radii and repeats, and nonnegative thread limits.")
    limits = list(dict.fromkeys([1, *args.threads]))
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    load_source(Path.cwd(), ("fit_isophotes",))
    import numpy as np

    from pynbodyext.imaging.image import ImageData

    size = args.size
    print(f"{size} x {size}, OMP_NUM_THREADS={os.getenv('OMP_NUM_THREADS', 'runtime default')}")
    y, x = np.ogrid[:size, :size]
    y, x = y + 0.5 - size / 2, x + 0.5 - size / 2
    pa = 0.47
    u = np.cos(pa) * x + np.sin(pa) * y
    v = np.cos(pa) * y - np.sin(pa) * x
    image = ImageData(np.exp(-np.hypot(u, v / 0.72) / (size * 0.13)))
    radii = np.linspace(4, 0.45 * size, args.radii)
    print("Free geometry")
    compare(image, {"sma": radii, "eps": 0.25, "pa": pa}, limits, args.repeats)
    print("Fixed geometry")
    fixed = {"sma": radii, "eps": 0.28, "pa": pa, "fix_eps": True, "fix_pa": True, "fix_center": True}
    compare(image, fixed, limits, args.repeats)


if __name__ == "__main__":
    main()
