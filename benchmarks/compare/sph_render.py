"""Compare independent and shared upstream SPH projections, optionally on a TNG zoom.

Run from the checkout root. The synthetic mode needs no external data.
Supply --snapshot and --cache to measure first preparation and verified cache
replay. Use an empty cache directory for a cold run. Timings are wall seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pynbody
from pynbody.array import SimArray

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender


def compare(candidate, reference, *, exact):
    """Record errors on common finite support, counting changes to masks and zeros separately."""
    a, b = np.asarray(candidate), np.asarray(reference)
    if a.shape != b.shape:
        raise AssertionError(f"Shape mismatch {a.shape} vs {b.shape}")
    if getattr(candidate, "units", None) != getattr(reference, "units", None):
        raise AssertionError("Output units differ")
    if exact:
        np.testing.assert_array_equal(a, b)
    mask = np.isfinite(a) & np.isfinite(b)
    difference = np.abs(a[mask].astype(float) - b[mask].astype(float))
    denom = np.abs(b[mask].astype(float))
    nonzero = denom > 0
    relative = difference[nonzero] / denom[nonzero]
    return {
        "changed": int(np.count_nonzero(~((a == b) | (np.isnan(a) & np.isnan(b))))),
        "mask_changes": int(np.count_nonzero(np.isfinite(a) != np.isfinite(b))),
        "zero_changes": int(np.count_nonzero((a == 0) != (b == 0))),
        "max_abs": float(difference.max(initial=0)),
        "p99_relative": float(np.quantile(relative, 0.99)) if relative.size else None,
        "l1_relative": float(difference.sum() / denom.sum()) if nonzero.any() else None,
    }


def batches(result, keys, workers, repeats, prepared=None):
    """A new view per sample prevents a measured-map cache hit from timing as a projection."""

    def execute(mode):
        view = _CountingView(
            result, sampling="pynbody", workers=workers if mode == "parallel" else 1, prepared=prepared
        )
        start = perf_counter()
        fields = {key: view[key] for key in keys} if mode == "independent" else view.query(*keys)
        return perf_counter() - start, len(view.calls), fields

    times = {key: [] for key in ("independent", "serial", "parallel")}
    report = {"calls": {}, "seconds": times}
    _, _, reference = execute("independent")
    for i in range(repeats):
        for mode in list(times) if i % 2 == 0 else reversed(times):
            elapsed, calls, fields = execute(mode)
            report["calls"][mode] = calls
            times[mode].append(elapsed)
            report[mode] = {k: compare(fields[k], reference[k], exact=True) for k in keys}
    report["median_seconds"] = {k: median(v) for k, v in times.items()}
    return report


class _CountingView(SphRender):
    """Count jobs without retaining large argument arrays in mock objects."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def _render_cells(self, quantity):
        self.calls.append(None)
        return super()._render_cells(quantity)


def synthetic(particles, resolution, workers, repeats):
    rng = np.random.default_rng(72)
    sim = pynbody.new(gas=particles)
    sim["pos"] = SimArray(rng.uniform(0, 10, (particles, 3)), "kpc")
    sim.properties["boxsize"] = SimArray(10.0, "kpc")
    sim["smooth"] = SimArray(rng.uniform(0.02, 0.17, particles), "kpc")
    sim["mass"] = SimArray(rng.lognormal(size=particles), "Msol")
    sim["heat"] = SimArray(rng.lognormal(5, 2, particles), "K")
    sim["flux"] = SimArray(rng.normal(size=particles), "km s^-1")
    view = (Bin1D("x", 0, 10, resolution) @ Bin1D("y", 0, 10, resolution))(sim)
    keys = ("mass.density", "heat.mean@mass", "flux.mean@mass")
    return {"particles": particles, **batches(view, keys, workers, repeats)}


def snapshot(path, resolution, workers, repeats, cache, reference):
    from examples import _box_maps as box
    from pynbodyext.calculate.bins import prepare_sph

    start = perf_counter()
    sim, plane = box.load_snapshot(path, resolution)
    report = {"load_seconds": perf_counter() - start}
    for name, family in (("dm", sim.dm), ("gas", sim.gas)):
        clock = perf_counter()
        result = plane(family)
        binned = perf_counter()
        prepared = prepare_sph(family, cache=cache)
        ready = perf_counter()
        view = result.sph_render(sampling="pynbody", workers=workers, prepared=prepared)
        if name == "dm":
            maps = {"D": view["mass.density"].in_units(box.SURFACE).image}
        else:
            maps.update(box.gas_images(view))
        report[name] = {
            "particles": len(family),
            "bins_seconds": binned - clock,
            "smooth_seconds": ready - binned,
            "cache_hit": prepared.cache_hit,
            "maps_seconds": perf_counter() - ready,
        }
    report["total_seconds"] = perf_counter() - start
    if reference:
        old, _, _ = box.read(reference)
        report["comparison"] = {}
        for key, img in maps.items():
            if pynbody.units.Unit(img.units) != pynbody.units.Unit(old[key].units):
                raise AssertionError(f"Unit mismatch for {key}")
            np.testing.assert_array_equal(img.extent, old[key].extent)
            report["comparison"][key] = compare(img.data, old[key].data, exact=True)
    report["gas_batches"] = batches(
        result, ("mass.density", "temp.mean@mass", "Bmag.mean@mass"), workers, repeats, prepared
    )
    return report


def zoom_comparison(path, resolution, reference):
    from examples import _zoom_maps as zoom

    start = perf_counter()
    full = zoom.measure(path, resolution)
    took = perf_counter() - start
    start = perf_counter()
    fast = zoom.measure(path, resolution, approximate=True)
    report = {"full_seconds": took, "approximate_seconds": perf_counter() - start}
    old = zoom.read(reference) if reference else None
    for key in ("box", "slab", "zoom", "halo", "group", "galaxy"):
        if old is not None:
            compare(fast[key], old[key], exact=True)
        report[key] = compare(fast[key], full[key], exact=key in ("box", "slab"))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--box-reference", type=Path, help="Existing box_plot NPZ for strict comparison")
    parser.add_argument("--zoom", action="store_true", help="Also compare full and approximate zoom maps")
    parser.add_argument("--zoom-reference", type=Path, help="Earlier approximate zoom NPZ to reproduce")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--particles", type=int, default=100000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    n = args.resolution if args.resolution is not None else (1000 if args.snapshot else 256)
    if min(args.workers, args.particles, args.repeats) < 1 or n < 4:
        parser.error("Use positive counts and a resolution of at least four.")
    if not args.snapshot and (args.zoom or args.cache or args.box_reference or args.zoom_reference):
        parser.error("The cache, reference and zoom options require --snapshot.")
    report = {
        "resolution": n,
        "workers": args.workers,
        "repeats": args.repeats,
        "numpy": np.__version__,
        "pynbody": pynbody.__version__,
        "pynbody_threads": pynbody.config["number_of_threads"],
        "omp_threads": os.getenv("OMP_NUM_THREADS"),
        "neighbors": pynbody.config["sph"]["smooth-particles"],
    }
    if args.snapshot:
        report["box"] = snapshot(args.snapshot, n, args.workers, args.repeats, args.cache, args.box_reference)
        if args.zoom or args.zoom_reference:
            report["zoom"] = zoom_comparison(args.snapshot, n, args.zoom_reference)
    else:
        report["synthetic"] = synthetic(args.particles, n, args.workers, args.repeats)
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf8")
    print(payload)


if __name__ == "__main__":
    main()
