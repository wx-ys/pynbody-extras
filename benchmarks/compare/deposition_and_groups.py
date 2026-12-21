"""Compare particle deposition, clumps, catalogue pairs and chunked profiles."""

import gc
import tracemalloc
from pathlib import Path
from time import perf_counter

from _comparison import run_comparison


def run(snapshot: Path, repeats: int) -> tuple[dict, dict]:
    import numpy as np

    timings, results = {}, {}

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

    def record(name, data, keys):
        for key in keys:
            field = data[key] if isinstance(data, dict) else getattr(data, key)
            results[name + "_" + key] = np.asarray(field)
            if hasattr(field, "units"):
                results[name + "_" + key + "_unit"] = str(field.units)

    rng = np.random.default_rng(347)
    particles(rng, measure, record)
    catalogues(rng, measure, record)
    chunks(snapshot, measure, record)
    return timings, results


def particles(rng, measure, record):
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.properties.clumps import ParticleClumps
    from pynbodyext.properties.fields import ParticleDeposit

    gas = pynbody.new(gas=20_000)
    gas["pos"] = SimArray(rng.random((len(gas), 3)), "kpc")
    gas["vel"] = SimArray(rng.normal(size=(len(gas), 3)), "km s^-1")
    gas["mass"] = SimArray(rng.uniform(0.25, 2, len(gas)), "Msol")
    gas["smooth"] = SimArray(np.full(len(gas), 0.02), "kpc")
    gas["rho"] = SimArray(rng.uniform(0.0, 1.0, len(gas)), "Msol kpc^-3")
    cube = Bin1D("x", 0, 1, 32) @ Bin1D("y", 0, 1, 32) @ Bin1D("z", 0, 1, 32)
    plane = Bin1D("y", 0, 1, 64) @ Bin1D("x", 0, 1, 64)
    mass = ParticleDeposit(cube, method="sph")
    velocity = ParticleDeposit(plane, "vel", method="sph", periodic=True, weight_field="mass")
    for name, calc, column in (("sph3", mass, "values"), ("sph2", velocity, "weight")):
        grid = measure(name, lambda calc=calc: calc(gas))
        np.testing.assert_allclose(np.asarray(grid[column]).sum(), np.asarray(gas["mass"]).sum(), rtol=1e-13)
        record(name, grid, ("values", "density" if column == "values" else "weight", "cell_measure"))
    nested = ParticleClumps(0.035, box_size=1.0, density_thresholds=[0.0, 0.5, 0.8])
    for name, calc in (("fof", ParticleClumps(0.035)), ("hierarchy", nested)):
        result = measure(name, lambda calc=calc: calc(gas))
        record(name, result, ("labels", "count", "parent", "level", "is_leaf", "mass", "density_thresholds"))


def catalogues(rng, measure, record):
    import numpy as np

    from pynbodyext.properties.clustering import neighbour_red_fraction, periodic_correlation

    pos = rng.random((2000, 3))
    red = rng.random(len(pos)) > 0.5
    weights = rng.uniform(0.25, 1.75, len(pos))
    edges = np.linspace(0, 0.1, 11)
    corr = measure("correlation", lambda: periodic_correlation(pos, edges, boxsize=1.0))
    record("correlation", corr, ("edges", "pair_weight", "count", "total_weight", "expected", "xi"))
    for name, w in (("jackknife", None), ("weighted", weights)):
        result = measure(name, lambda w=w: neighbour_red_fraction(pos, red, edges, boxsize=1.0, divisions=4, weights=w))
        record(name, result, ("edges", "pair_weight", "red_weight", "fraction", "jackknife", "error"))


def chunks(snapshot, measure, record):
    import numpy as np
    import pynbody

    from pynbodyext.properties.particle_chunks import ChunkedProfile

    snap = pynbody.load(str(snapshot))
    for key in ("pos", "mass", "vel"):
        snap[key]
    edge = np.linspace(-10, 10, 129)
    profile = ChunkedProfile({"x": edge, "y": edge}, ("vel",), weight_field="mass", chunk_size=32768)
    result = measure("profile", lambda: profile(snap))
    print("particles", result["total_count"], "selected", int(result["count"].sum()))
    record("profile", result, ("count", "weight", "total_count", "excluded_count"))
    record("profile", result["fields"]["vel"], ("sum", "weighted_sum", "mean", "m2", "variance", "std"))


if __name__ == "__main__":
    run_comparison(__doc__, run, ("sph_deposit", "clump_groups", "chunk_moments"))
