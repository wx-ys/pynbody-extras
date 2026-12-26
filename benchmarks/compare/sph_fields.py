"""Compare independent fields with one SPH batch and verify every map and mask."""

import argparse
import gc
import os
import tracemalloc
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from _comparison import load_source


def benchmark(size, resolution, repeats, numpy_only):
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.calculate.bins import SphRender
    from pynbodyext.calculate.bins._sph import scatter as _sph_scatter

    rng = np.random.default_rng(105)
    sim = pynbody.new(gas=size)
    sim["pos"] = SimArray(rng.uniform(0, 10, (size, 3)), "kpc")
    sim["mass"] = SimArray(rng.lognormal(size=size), "Msol")
    sim["smooth"] = SimArray(rng.uniform(0.03, 0.14, size), "kpc")
    sim["temperature"] = SimArray(rng.lognormal(5, 2, size), "K")
    sim["temperature"][::97] = np.nan
    sim["vel"] = SimArray(rng.normal(0, 100, (size, 3)), "km s^-1")
    view = (Bin1D("x", 0, 10, resolution) @ Bin1D("y", 0, 10, resolution))(sim)
    keys = ("mass.density", "temperature.mean@mass", "vx.mean@mass", "vy.mean@mass", "vz.mean@mass")

    def separate():
        render = SphRender(view)
        return {key: render[key] for key in keys}

    def batch():
        return SphRender(view).query(*keys)

    with patch.object(_sph_scatter, "native_pair_builder", lambda: None) if numpy_only else nullcontext():
        print(f"native={_sph_scatter.native_pair_builder() is not None}  particles={size}  pixels={resolution}²")
        measure_fields(separate, batch, repeats)
    measure_index(sim, repeats)


def measure_fields(separate, batch, repeats):
    import numpy as np

    from pynbodyext.calculate.bins import sph_render

    from pynbodyext.calculate.bins._sph import scatter

    calls = 0

    def counted(builder):
        def invoke(*args, **kwargs):
            nonlocal calls
            calls += 1
            return builder(*args, **kwargs)
        return invoke

    fused = scatter.native_sum_builder()
    with patch.object(sph_render, "pairs_for_slab", counted(sph_render.pairs_for_slab)), patch.object(
        scatter, "native_sum_builder", lambda: counted(fused) if fused is not None else None
    ):
        ref = separate()
        separate_count, calls = calls, 0
        result = batch()
    for key in ref:
        np.testing.assert_array_equal(ref[key], result[key], err_msg=key)
        if ref[key].units != result[key].units:
            raise ValueError(f"Units changed for {key}.")
    print(f"identical maps and units, slab builds {separate_count} -> {calls}")
    times = {separate: [], batch: []}
    for i in range(repeats):
        for run in (separate, batch) if i % 2 else (batch, separate):
            start = perf_counter()
            run()
            times[run].append((perf_counter() - start) * 1000)
    for run, samples in times.items():
        gc.collect()
        tracemalloc.start()
        run()
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
        print(f"{run.__name__} median {median(samples):.2f} ms, traced peak {peak:.2f} MiB")


def measure_index(sim, repeats):
    import numpy as np

    from pynbodyext import viz

    start = perf_counter()
    index = viz.SpatialIndex(sim["pos"], support=2 * sim["smooth"])
    order = index.sample(1)
    build_ms = (perf_counter() - start) * 1000
    sample_ms, sphere_ms = [], []
    for _ in range(repeats):
        start = perf_counter()
        rows = index.sample(0.1)
        sample_ms.append((perf_counter() - start) * 1000)
        start = perf_counter()
        selected = index.sphere([5, 5, 5], 1)
        sphere_ms.append((perf_counter() - start) * 1000)
    np.testing.assert_array_equal(rows, order[: len(rows)])
    expected = np.linalg.norm(np.asarray(sim["pos"]) - 5, axis=1) <= 1 + 2 * np.asarray(sim["smooth"])
    np.testing.assert_array_equal(np.sort(selected), np.flatnonzero(expected))
    print(f"index + order {build_ms:.2f} ms, 10% sample {median(sample_ms):.3f} ms, sphere {median(sphere_ms):.3f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=16384)
    parser.add_argument("--resolution", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--numpy", action="store_true")
    args = parser.parse_args()
    if min(args.size, args.resolution, args.repeats) <= 0:
        parser.error("Choose positive particle, resolution and repeat counts.")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    load_source(Path.cwd(), ("scatter_pairs",))
    benchmark(args.size, args.resolution, args.repeats, args.numpy)
