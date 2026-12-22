"""Check a split AREPO snapshot and benchmark shared periodic mesh fields.

Run from the repository root with --snapshot DIR --inspect to check all gas
without building a mesh. For example, --snapshot DIR --sites 512 --method both
reconstructs a seeded subset in the original periodic box. This subsampling
changes the cells and mass budget. Only the selected masses enter the checks.
The snapshot is opened read-only and grid files live in a temporary directory.
"""

import argparse
import json
import re
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import h5py
import numpy as np
from pynbody.array import SimArray
from pynbody.units import Unit

from pynbodyext import viz

_UNITS = {"vx": "km s^-1", "u": "km^2 s^-2", "density": "Msol kpc^-3"}
_SEED = 6181


@dataclass
class Snapshot:
    """Gas arrays in physical kpc, Msol, km/s and (km/s)^2, in numeric shard order."""

    sites: np.ndarray
    mass: np.ndarray
    vx: np.ndarray
    u: np.ndarray
    boxsize: float
    metadata: dict

    def volume(self, n_sites=None, seed=_SEED):
        """Build a periodic source from all gas or a sample without replacement."""
        selected = slice(None)
        if n_sites is not None and n_sites != len(self.mass):
            if not 0 < n_sites <= len(self.mass):
                raise ValueError("Choose a positive site count up to the gas count.")
            selected = np.sort(np.random.default_rng(seed).choice(len(self.mass), n_sites, replace=False))
        return viz.VoronoiVolume(
            self.sites[selected],
            boxsize=self.boxsize,
            mass=SimArray(self.mass[selected], "Msol", copy=False),
            vx=SimArray(self.vx[selected], _UNITS["vx"], copy=False),
            u=SimArray(self.u[selected], _UNITS["u"], copy=False),
        )


def _shards(path):
    """Require one snapshot family with contiguous numeric suffixes."""
    paths = sorted(path.glob("*.hdf5")) if path.is_dir() else [path]
    if not paths:
        raise FileNotFoundError("No HDF5 snapshot shards found.")
    first = paths[0]
    match = re.fullmatch(r"(.+)\.(\d+)\.hdf5", first.name)
    if not match and len(paths) == 1:
        return paths
    if not match:
        raise ValueError("Select a directory containing one split snapshot.")
    with h5py.File(first, "r") as f:
        count = int(f["Header"].attrs["NumFilesPerSnapshot"])
    parts = [first.with_name(f"{match[1]}.{i}.hdf5") for i in range(count)]
    if not parts or (path.is_dir() and set(paths) != set(parts)) or not all(p.is_file() for p in parts):
        raise ValueError("Missing or unexpected snapshot shards.")
    return parts


def _factor(dataset, a, h, unit, cgs):
    """Apply each dataset's cosmological scaling before converting from CGS."""
    attrs = dataset.attrs
    factor = float(attrs["to_cgs"]) * a ** float(attrs["a_scaling"]) * h ** float(attrs["h_scaling"])
    factor /= Unit(unit).ratio(cgs)
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError(f"Invalid conversion factor for {dataset.name}.")
    return float(factor)


def _fold_and_check(sites, boxsize, mass, label):
    """Count exact periodic duplicates and refuse to silently discard any source."""
    sites %= boxsize
    sites[sites == boxsize] = 0
    order = np.lexsort(sites.T)
    sorted_sites = sites[order]
    equal = np.all(sorted_sites[1:] == sorted_sites[:-1], axis=1)
    extra = int(equal.sum())
    if extra:
        involved = np.r_[False, equal] | np.r_[equal, False]
        groups = int(involved.sum()) - extra
        raise ValueError(
            f"{label} periodic coordinates contain {groups} duplicate groups and {extra} excess rows "
            f"with {mass[order[involved]].sum():.17g} Msol in the groups. Resolve duplicates before meshing."
        )
    return extra


def load_snapshot(path):
    """Read gas from a snapshot directory or shard. Validate all particle totals."""
    paths = _shards(Path(path))
    start = 0
    factors = None
    for i, part in enumerate(paths):
        with h5py.File(part, "r") as f:
            header = f["Header"].attrs
            counts = np.asarray(header["NumPart_ThisFile"], dtype=np.int64)
            totals = np.asarray(header["NumPart_Total"], dtype=np.int64)
            totals += np.asarray(header.get("NumPart_Total_HighWord", 0), dtype=np.int64) << 32
            params = tuple(float(header[k]) for k in ("Time", "HubbleParam", "BoxSize"))
            if i == 0:
                expected = totals
                seen = np.zeros_like(expected)
                a, h, box = params
                if not np.all(np.isfinite(params)) or min(params) <= 0 or expected[0] <= 0:
                    raise ValueError("Expected gas and a positive scale factor, Hubble parameter and box length.")
                sites = np.empty((expected[0], 3))
                mass, vx, u = (np.empty(expected[0]) for _ in range(3))
            if (
                params != (a, h, box)
                or int(header["NumFilesPerSnapshot"]) != len(paths)
                or not np.array_equal(totals, expected)
                or counts.shape != expected.shape
                or np.any(counts < 0)
            ):
                raise ValueError(f"Inconsistent snapshot header in {part.name}.")
            seen += counts
            if np.any(seen > expected):
                raise ValueError("The shard counts exceed the snapshot totals.")
            n = int(counts[0])
            if not n:
                continue
            gas = f["PartType0"]
            xyz, m, vel, energy = (gas[key] for key in ("Coordinates", "Masses", "Velocities", "InternalEnergy"))
            if xyz.shape != (n, 3) or vel.shape != (n, 3) or m.shape != (n,) or energy.shape != (n,):
                raise ValueError(f"Gas arrays disagree with the header in {part.name}.")
            scales = {
                "kpc": _factor(xyz, a, h, "kpc", "cm"),
                "Msol": _factor(m, a, h, "Msol", "g"),
                "km_s": _factor(vel, a, h, _UNITS["vx"], "cm s^-1"),
                "km2_s2": _factor(energy, a, h, _UNITS["u"], "cm^2 s^-2"),
            }
            if factors is not None and factors != scales:
                raise ValueError(f"Inconsistent dataset scales in {part.name}.")
            factors = scales
            sl = slice(start, start + n)
            sites[sl], mass[sl], vx[sl], u[sl] = xyz[:], m[:], vel[:, 0], energy[:]
            start += n
    if not np.array_equal(seen, expected) or factors is None:
        raise ValueError("Shard counts do not add up to the snapshot totals.")
    mass *= factors["Msol"]
    vx *= factors["km_s"]
    u *= factors["km2_s2"]
    if any(not np.isfinite(arr).all() for arr in (sites, mass, vx, u)) or np.any(mass < 0):
        raise ValueError("Expected finite gas data and nonnegative masses.")
    native_duplicates = _fold_and_check(sites, box, mass, "Native")
    box *= factors["kpc"]
    sites *= factors["kpc"]
    physical_duplicates = _fold_and_check(sites, box, mass, "Physical")
    metadata = {
        "shards": len(paths),
        "particle_counts": seen.tolist(),
        "scale_factor": a,
        "h": h,
        "physical_factors": factors,
        "box_kpc": box,
        "gas_mass_msol": float(mass.sum()),
        "duplicate_rows_native": native_duplicates,
        "duplicate_rows_physical": physical_duplicates,
    }
    return Snapshot(sites, mass, vx, u, box, metadata)


def _integral(density, widths):
    return float(np.einsum("ijk,i,j,k", np.asarray(density), *widths))


def _run(volume, points, box, method, args):
    """Compare shared and separate field sampling and check both mass grids."""
    started = perf_counter()
    index = viz.prepare_mesh(volume, method=method, workers=args.workers if method == "dtfe" else 1)
    model = index.interpolate(fields=("vx", "u"), masses={"density": "mass"})
    built = perf_counter()
    samples = model.sample(points, batch_size=args.batch_size)
    sampled = perf_counter()
    separate = {name: model[name].sample(points, batch_size=args.batch_size) for name in _UNITS}
    finished = perf_counter()
    shifted = model.sample(points + np.array([1, -1, 2]) * box, batch_size=args.batch_size)
    drift = {}
    for name, unit in _UNITS.items():
        np.testing.assert_allclose(samples[name].units.ratio(unit), 1)
        values = np.asarray(samples[name])
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite periodic sample for {name}.")
        np.testing.assert_allclose(values, separate[name], rtol=2e-12)
        scale = max(float(np.abs(values).max()), np.finfo(float).tiny)
        np.testing.assert_allclose(values, shifted[name], rtol=1e-8, atol=1e-11 * scale)
        drift[name] = float(np.max(np.abs(values - np.asarray(shifted[name]))) / scale)

    expected = float(np.asarray(volume["mass"]).sum())
    if not np.isfinite(expected) or expected <= 0:
        raise ValueError("Choose a selection with finite positive gas mass.")
    options = {"resolution": args.resolution, "batch_size": args.batch_size}
    start = perf_counter()
    grid = viz.resample(model, **options)
    grid_ms = 1000 * (perf_counter() - start)
    widths = tuple(np.diff(np.asarray(axis)) for axis in grid.edges)
    total = _integral(grid["density"], widths)
    with TemporaryDirectory(prefix="mesh-") as tmp:
        path = Path(tmp) / "gas.h5"
        start = perf_counter()
        ref = viz.write_grid(path, model, **options, block_shape=tuple(args.block_shape))
        write_ms = 1000 * (perf_counter() - start)
        size = path.stat().st_size
        region = (slice(1, args.resolution), slice(0, args.resolution // 2), slice(0, 1))
        crop = viz.HDF5Storage(path.parent).read(ref, region=region, fields=["vx", "density"])
        if crop.periodic or "u" in crop:
            raise ValueError("Expected a finite crop of the requested fields.")
        for name in ("vx", "density"):
            np.testing.assert_allclose(crop[name].units.ratio(_UNITS[name]), 1)
            np.testing.assert_allclose(crop[name], grid[name][region], rtol=2e-12)
        with h5py.File(path, "r") as f:
            density = f["density"]
            stored = fsum(
                _integral(density[sl], tuple(w[s] for w, s in zip(widths, sl, strict=True)))
                for sl in density.iter_chunks()
            )
    np.testing.assert_allclose([total, stored], expected, rtol=2e-12, atol=0)
    return {
        "method": method,
        "build_ms": (built - started) * 1000,
        "shared_sample_ms": (sampled - built) * 1000,
        "separate_sample_ms": (finished - sampled) * 1000,
        "max_shift_error_over_peak": drift,
        "grid_ms": grid_ms,
        "write_ms": write_ms,
        "file_bytes": size,
        "grid_mass_relative_error": total / expected - 1,
        "disk_mass_relative_error": stored / expected - 1,
        "crop_shape": list(crop["density"].shape),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true", help="Validate all shards and stop before mesh construction.")
    parser.add_argument("--sites", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1, help="Parallel workers for periodic DTFE construction.")
    parser.add_argument("--seed", type=int, default=_SEED)
    parser.add_argument("--method", choices=("dtfe", "natural_neighbor", "both"), default="both")
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--resolution", type=int, default=6)
    parser.add_argument("--block-shape", type=int, nargs=3, default=(3, 4, 5))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    counts = (args.sites, args.queries, args.batch_size, args.workers, *args.block_shape)
    if args.resolution < 2 or min(counts) <= 0 or args.seed < 0:
        parser.error("Use resolution >= 2, positive counts and a nonnegative seed.")
    data = load_snapshot(args.snapshot)
    result = {"snapshot": data.metadata}
    if not args.inspect:
        volume = data.volume(args.sites, args.seed)
        points = np.random.default_rng(args.seed + 1).random((args.queries, 3)) * data.boxsize
        methods = ("dtfe", "natural_neighbor") if args.method == "both" else (args.method,)
        result["selection"] = {
            "subset": args.sites < len(data.mass),
            "sites": args.sites,
            "mass_msol": float(np.asarray(volume["mass"]).sum()),
            "seed": args.seed,
            "queries": args.queries,
            "resolution": args.resolution,
            "block_shape": args.block_shape,
            "batch_size": args.batch_size,
            "dtfe_workers": args.workers,
        }
        result["checks"] = [_run(volume, points, data.boxsize, method, args) for method in methods]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
