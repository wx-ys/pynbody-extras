"""Compare bin percentiles, velocity pairs and ellipsoidal shell fits."""

from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from _comparison import run_comparison


def run(snapshot: Path, repeats: int) -> tuple[dict, dict]:
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.calculate import Bin1D
    from pynbodyext.extensions.properties import shape, turbulence

    timings, outputs = {}, {}

    def measure(name, function, prepare=lambda: None):
        samples = []
        for _ in range(repeats + 1):
            arg = prepare()
            start = perf_counter()
            result = function(arg)
            samples.append((perf_counter() - start) * 1000)
        timings["ms_" + name] = np.array(samples[1:])
        print(f"{name:30} {np.median(samples[1:]):9.3f} ms", flush=True)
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


if __name__ == "__main__":
    run_comparison(__doc__, run, ("bin_percentile", "ellipsoid_indices"))
