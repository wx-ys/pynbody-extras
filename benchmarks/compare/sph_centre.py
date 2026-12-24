"""Measure one 2-D centre-sampling variant per process and verify saved results."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pynbody
from pynbody.array import SimArray

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.compare.viz_mesh_scaling import peak_mib
from pynbodyext.calculate import Bin1D, prepare_sph
from pynbodyext.calculate.bins import SphRender, sph_render
from pynbodyext.calculate.bins._sph import scatter as _sph_scatter


def synthetic(case, resolution):
    """Exercise short scans, sparse events, overlapping support and wide outliers."""
    rng = np.random.default_rng(73)
    n = {"small": 256, "sparse": 32768, "dense": 4608, "wide": 8192}[case]
    sim = pynbody.new(gas=n)
    sim["pos"] = SimArray(rng.uniform(0, 10, (n, 3)), "kpc")
    sim["mass"] = SimArray(rng.lognormal(size=n), "Msol")
    sim["temp"] = SimArray(rng.lognormal(5, 2, n), "K")
    sim["Bmag"] = SimArray(rng.normal(size=n), "1")
    sim["temp"][::107] = np.nan
    h = rng.uniform(0.01, 0.045, n)
    if case == "dense":
        h[:] = 3.0
    elif case == "wide":
        h[::109] = 2.0**36
    sim["smooth"] = SimArray(h, "kpc")
    plane = Bin1D("x", 0, 10, resolution) @ Bin1D("y", 0, 10, resolution)
    return sim, plane(sim.gas)


def measure(result, keys, variant, prepared):
    """Time a fresh view, including selection, event construction and column gathers."""
    counters = {
        "indexed": False,
        "pairs": 0,
        "visits": 0,
        "fused_slabs": 0,
        "pair_s": 0.0,
        "reduction_s": 0.0,
        "fused_s": 0.0,
        "index_s": 0.0,
    }
    pairs, reduce = sph_render.pairs_for_slab, SphRender._reduce_slab
    index, sums = _sph_scatter.native_slab_index(), _sph_scatter.native_sum_builder()

    def count_pairs(*args):
        start = perf_counter()
        data = pairs(*args)
        counters["pair_s"] += perf_counter() - start
        counters["visits"] += len(args[0])
        counters["pairs"] += len(data[0])
        return data

    def count_reductions(*args):
        start = perf_counter()
        data = reduce(*args)
        counters["reduction_s"] += perf_counter() - start
        return data

    def build_index(*args):
        start = perf_counter()
        data = index(*args)
        counters["index_s"] += perf_counter() - start
        counters["indexed"] = True
        return data

    def fused(*args, **kwargs):
        start = perf_counter()
        data = sums(*args, **kwargs)
        counters["fused_s"] += perf_counter() - start
        counters["fused_slabs"] += 1
        counters["visits"] += len(args[0])
        return data

    with ExitStack() as stack:
        stack.enter_context(patch.object(sph_render, "pairs_for_slab", count_pairs))
        stack.enter_context(patch.object(SphRender, "_reduce_slab", staticmethod(count_reductions)))
        enable_index = index is not None and variant != "scan"
        enable_sums = sums is not None and variant == "auto"
        stack.enter_context(
            patch.object(_sph_scatter, "native_slab_index", lambda: build_index if enable_index else None)
        )
        stack.enter_context(patch.object(_sph_scatter, "native_sum_builder", lambda: fused if enable_sums else None))
        start = perf_counter()
        fields = SphRender(result, prepared=prepared).query(*keys)
        counters["seconds"] = perf_counter() - start
    return fields, counters


def payload(fields):
    arrays = {"order": np.asarray(list(fields))}
    for key, field in fields.items():
        arrays[key] = np.asarray(field)
        arrays[key + "_name"] = np.asarray(field.name)
        arrays[key + "_units"] = np.asarray(str(field.units))
        arrays[key + "_extent"] = np.asarray(field.image.extent)
    return arrays


def save(path, fields):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(path, **payload(fields))


def compare(path, fields):
    with np.load(path, allow_pickle=False) as old:
        for key, value in payload(fields).items():
            if key.endswith("_units") and str(old[key]) != str(value):
                assert pynbody.units.Unit(str(old[key])) == pynbody.units.Unit(str(value)), key
            else:
                np.testing.assert_array_equal(value, old[key], err_msg=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--case", choices=["small", "sparse", "dense", "wide"])
    source.add_argument("--snapshot", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--variant", choices=["scan", "index", "auto"], default="auto")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or (args.resolution is not None and args.resolution < 4):
        parser.error("Use at least four pixels per side and a positive repeat count.")
    if args.cache and not args.snapshot:
        parser.error("--cache requires --snapshot")
    if not all(
        (_sph_scatter.native_pair_builder(), _sph_scatter.native_slab_index(), _sph_scatter.native_sum_builder())
    ):
        parser.error("Rebuild the native extension before comparing centre samplers.")
    case = args.case or "sparse"
    resolution = args.resolution or (
        1000 if args.snapshot else {"small": 32, "sparse": 512, "dense": 48, "wide": 192}[case]
    )
    start = perf_counter()
    if args.snapshot:
        from examples import _box_maps

        sim, plane = _box_maps.load_snapshot(args.snapshot, resolution)
        result = plane(sim.gas)
        prepared = prepare_sph(sim.gas, cache=args.cache)
    else:
        sim, result = synthetic(case, resolution)
        prepared = None
    report = {
        "setup_s": perf_counter() - start,
        "variant": args.variant,
        "case": "snapshot" if args.snapshot else case,
        "resolution": resolution,
        "particles": len(sim.gas),
        "threads": os.environ.get("OMP_NUM_THREADS"),
        "cache_hit": prepared.cache_hit if prepared else None,
    }
    keys = (
        ("mass.density", "temp.mean@mass", "Bmag.mean@mass")
        if args.mixed
        else ("count", "mass.density", "temp.sum@mass")
    )
    runs = []
    for i in range(args.repeats):
        fields, counters = measure(result, keys, args.variant, prepared)
        runs.append(counters)
        if args.compare:
            compare(args.compare, fields)
        if not i:
            reference = payload(fields)
            if args.save:
                save(args.save, fields)
        else:
            for name, array in payload(fields).items():
                np.testing.assert_array_equal(array, reference[name], err_msg=name)
    report.update(keys=keys, runs=runs, median_s=median(item["seconds"] for item in runs), peak_mib=peak_mib())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
