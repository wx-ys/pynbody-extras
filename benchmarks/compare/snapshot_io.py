"""Compare lazy, mixed-family take reads with bounded physical columns.

Run from the repository root with one or more cosmological AREPO or TNG
files or snapshot directories. Assumes the default pynbody family map and
type 3 tracers. Reads all material IDs and phase-space columns once through
the stream, retaining only one block and a sparse native snapshot by
default. With --all-ids also materialize the full native ID column.
"""

import argparse
import gc
import hashlib
import json
import tracemalloc
import weakref
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from pynbodyext.properties import HydrogenPartition, inspect_arepo, iter_arepo_particles
from pynbodyext.snapshots import load_arepo

_PHASE = {"ParticleIDs": "iord", "Masses": "mass", "Coordinates": "pos", "Velocities": "vel"}
_GAS = {"Density": "rho", "InternalEnergy": "u"}
_HYDROGEN = ("GFM_Metals", "NeutralHydrogenAbundance", "ElectronAbundance")


def _indices(count, rows):
    # Include both ends of each type without floating-point index arithmetic.
    step = max(1, (count - 1) // (rows - 1))
    return np.unique(np.r_[np.arange(0, count, step, dtype=np.int64)[: rows - 1], count - 1])


def _compare_blocks(path, kind, selected, view, chunk_size):
    fields = _PHASE.copy()
    if kind == 0:
        fields.update(_GAS)
        fields.update((key, key) for key in _HYDROGEN if key in view.loadable_keys())
    if kind == 4 and "aform" in view.loadable_keys():
        fields["GFM_StellarFormationTime"] = "aform"
    start = 0
    digest = hashlib.sha256()
    for block in iter_arepo_particles(path, family=kind, fields=tuple(fields), chunk_size=chunk_size):
        ids = np.asarray(block["ParticleIDs"])
        digest.update(ids)
        stop = start + len(ids)
        lo, hi = np.searchsorted(selected, [start, stop])
        if lo < hi:
            rows = selected[lo:hi] - start
            for raw, key in fields.items():
                actual = view[key][lo:hi]
                expected = np.asarray(block[raw])[rows]
                if actual.shape != expected.shape:
                    raise AssertionError((kind, key, actual.shape, expected.shape))
                if key == "iord":
                    np.testing.assert_array_equal(np.asarray(actual), expected, strict=True)
                else:
                    np.testing.assert_allclose(
                        actual.in_units(block[raw].units),
                        expected,
                        rtol=4e-7,
                        atol=0,
                        equal_nan=False,
                        err_msg=f"PartType{kind}/{raw}",
                    )
        start = stop
    return start, digest.hexdigest()


def _check_full_ids(path, counts, digests):
    full = load_arepo(path)
    ids = np.asarray(full["iord"])
    lo = 0
    for kind, expected in digests.items():
        hi = lo + counts[kind]
        if hashlib.sha256(ids[lo:hi]).hexdigest() != expected:
            raise AssertionError(f"PartType{kind} full ID order or dtype differs from the stream")
        lo = hi
    if len(ids) != lo:
        raise AssertionError((len(ids), lo))


def verify(path, rows=64, chunk_size=65536, *, physical_first=False, all_ids=False):
    """Check row counts, ordered IDs, physical values and available gas species."""
    if rows < 2 or chunk_size < 1:
        raise ValueError("Use at least two sample rows and a positive chunk size.")
    info = inspect_arepo(path, fields=("ParticleIDs",))
    groups = {0: "gas", 1: "dm", 2: "dm", 4: "star", 5: "bh"}
    picks = {k: _indices(info.counts[k], rows) for k in groups if info.counts[k]}
    offset = 0
    take = []
    for k, selected in picks.items():
        take.append(selected + offset)
        offset += info.counts[k]
    gc.collect()
    tracemalloc.start()
    try:
        start = perf_counter()
        sim = load_arepo(path, take=np.concatenate(take))
        if sim.keys() or sim.family_keys():
            raise AssertionError("Opening the file materialized particle columns")
        if physical_first:
            sim.physical_units()
        for key in _PHASE.values():
            sim[key]
        lazy_seconds = perf_counter() - start
        if not physical_first:
            sim.physical_units()
        digests = {}
        for k, selected in picks.items():
            shift = len(picks[1]) if k == 2 and 1 in picks else 0
            view = getattr(sim, groups[k])[shift : shift + len(selected)]
            count, digests[k] = _compare_blocks(path, k, selected, view, chunk_size)
            if count != info.counts[k]:
                raise AssertionError((k, count, info.counts[k]))
        if all_ids:
            _check_full_ids(path, info.counts, digests)
        gas = sim.gas
        if set(_HYDROGEN[:2]) <= set(gas.loadable_keys()):
            reference = HydrogenPartition("NeutralHydrogenAbundance", hydrogen_fraction=("GFM_Metals", 0))(sim)
            for name in ("nH", "mH", "mNeutral"):
                np.testing.assert_allclose(gas[name].in_units(reference[name].units), reference[name], rtol=5e-12)
            if "HIIMassFraction" not in gas.loadable_keys():
                np.testing.assert_allclose(gas["mHII"].in_units("Msol"), reference["mHII"], rtol=5e-12)
        for name, fraction in (("mHI", "HIMassFraction"), ("mHII", "HIIMassFraction"), ("mH2", "H2IMassFraction")):
            if fraction in gas.loadable_keys():
                np.testing.assert_allclose(
                    gas[name].in_units("Msol"), gas["mass"].in_units("Msol") * gas[fraction], rtol=4e-7
                )
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {
        "snapshot": path.name,
        "material_rows": offset,
        "sample_rows": len(sim),
        "checked_all_ids": all_ids,
        "ordered_id_sha256": digests,
        "lazy_phase_seconds": lazy_seconds,
        "total_seconds": elapsed,
        "traced_peak_bytes": peak,
    }


def _open_sample(path):
    sim = load_arepo(path, take=slice(0, 8))
    fork = sim.get_copy_on_access_simsnap()
    np.testing.assert_array_equal(sim["iord"], fork["iord"], strict=True)
    return weakref.ref(sim), weakref.ref(fork)


def verify_reopens(paths, passes):
    """Check object lifetimes and report retained allocations after each complete pass."""
    for path in paths:
        _open_sample(path)
    gc.collect()
    files = h5py.h5f.get_obj_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE)
    retained = []
    tracemalloc.start()
    try:
        for turn in range(passes):
            order = reversed(paths) if turn % 2 else paths
            refs = [_open_sample(path) for path in order]
            gc.collect()
            if any(ref() is not None for pair in refs for ref in pair):
                raise AssertionError("A snapshot or copy-on-access fork survived collection")
            if h5py.h5f.get_obj_count(h5py.h5f.OBJ_ALL, h5py.h5f.OBJ_FILE) != files:
                raise AssertionError("HDF5 file count changed after collection")
            retained.append(tracemalloc.get_traced_memory()[0])
    finally:
        tracemalloc.stop()
    return {"h5py": h5py.__version__, "snapshots_per_pass": len(paths), "retained_bytes": retained}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--rows", type=int, default=64, help="Maximum sampled rows per type")
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--physical-first", action="store_true", help="Convert units before loading phase space")
    parser.add_argument("--all-ids", action="store_true", help="Compare the complete native ID column to the stream")
    parser.add_argument("--repeat-opens", type=int, help="Only diagnose repeated partial opens for this many passes")
    args = parser.parse_args()
    if args.repeat_opens is not None:
        if args.repeat_opens < 1:
            parser.error("--repeat-opens must be positive")
        print(json.dumps(verify_reopens(args.paths, args.repeat_opens)))
        return
    for path in args.paths:
        result = verify(path, args.rows, args.chunk_size, physical_first=args.physical_first, all_ids=args.all_ids)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
