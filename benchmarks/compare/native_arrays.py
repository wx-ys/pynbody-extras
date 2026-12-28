"""Measure a checkout from its root. Run this same file against both revisions."""

import argparse
import gc
import hashlib
import json
import os
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pynbody

sys.path.insert(0, str(Path.cwd()))

from pynbodyext import _native
from pynbodyext.calculate import Bin1D
from pynbodyext.calculate.bins import SphRender
from pynbodyext.gravity import KernelKind, calculate_acceleration, calculate_potential
from pynbodyext.properties import ParticleDeposit, PPVCube
from pynbodyext.kernels import grid_rays

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--snap", type=Path, default=Path(__file__).resolve().parents[2] / "testdata/gadget1.snap")
parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--check", type=Path, help="Previous run to compare array signatures against")
args = parser.parse_args()
threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
assert Path(_native.__file__).resolve().parent == Path.cwd() / "pynbodyext"
report = {"threads": threads, "native": _native.__file__, "cases": {}, "checks": {}}


def signature(value):
    if isinstance(value, dict):
        return {k: signature(v) for k, v in value.items() if isinstance(v, np.ndarray)}
    if isinstance(value, tuple):
        return [signature(v) for v in value]
    a = np.asarray(value)
    return [list(a.shape), str(a.dtype), str(getattr(value, "units", None)), hashlib.sha256(a.tobytes()).hexdigest()]


def measure(label, call, prepare=None):
    expected = signature(call(prepare()) if prepare else call())
    gc.collect()
    times = []
    for _ in range(args.runs):
        prepared = prepare() if prepare else None
        start = perf_counter_ns()
        result = call(prepared) if prepare else call()
        times.append((perf_counter_ns() - start) / 1e6)
        assert signature(result) == expected, label
        del result
    peaks = []
    for _ in range(2):
        gc.collect()
        prepared = prepare() if prepare else None
        tracemalloc.start()
        result = call(prepared) if prepare else call()
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert signature(result) == expected, label
        del result
    report["cases"][label] = {"ms": times, "peak": max(peaks), "arrays": expected}
    print(label, round(float(np.median(times)), 4), max(peaks), flush=True)


def gravity(gas):
    rng = np.random.default_rng(87)
    p = rng.random((100000, 3))
    mass = rng.random(len(p))
    targets = rng.random((128, 3))
    for dtype in (np.float64, np.float32):
        xyz, m = p.astype(dtype), mass.astype(dtype)
        for k in (0, 1, 8, 128):
            measure(
                f"raw {dtype.__name__} {k}",
                lambda xyz=xyz, k=k, m=m: _native.direct_accelerations_at_points_py(xyz, targets[:k], m, threads),
            )

    for k in (1, 8, 128):
        measure(
            f"Gadget direct {k}",
            lambda k=k: calculate_acceleration(gas, positions=targets[:k], method="direct", threads=threads),
        )
    measure(
        "Gadget potential",
        lambda: calculate_potential(
            gas, positions=targets, method="direct", threads=threads, softening=0.1, kernel=KernelKind.Plummer
        ),
    )
    measure("Gadget tree", lambda: calculate_acceleration(gas, positions=targets, method="tree", threads=threads))
    tree = _native.Octree(p[:32], mass[:32])
    measure("cached tree", lambda: tree.accelerations_at_points(p[::-1], 0.7, threads))

    # Named cases also cover both direct self loops and the parallel tree threshold.
    for dtype in (np.float32, np.float64):
        for n in (37, 512, 1025):
            x = p[:n].astype(dtype)
            m = mass[:n].astype(dtype)
            for layout in ("dense", "reversed"):
                if layout == "reversed":
                    x, m = x[::-1, ::-1], m[::-1]
                for kind in (None, 0, 1):
                    h = None if kind is None else np.broadcast_to(dtype(0.25), n)
                    tree = _native.Octree(x, m, 8, 3, h, kind)
                    key = f"{dtype.__name__} {n} {layout} {kind}"
                    report["checks"][key] = signature(
                        (
                            _native.direct_accelerations_py(x, m, threads, h, kind),
                            _native.direct_potentials_py(x, m, threads, h, kind),
                            _native.direct_accelerations_at_points_py(x, targets, m, threads, h, kind),
                            _native.direct_potentials_at_points_py(x, targets, m, threads, h, kind),
                            tree.compute_accelerations(0.7, threads),
                            tree.compute_potentials(0.7, threads),
                            tree.accelerations_at_points(p[:1025, ::-1], 0.7, threads),
                            tree.potentials_at_points(p[:1025, ::-1], 0.7, threads),
                        )
                    )


def scatter(gas):
    from pynbody.array import SimArray
    from pynbody.sph import kernels

    n = 100000
    rng = np.random.default_rng(4901)
    pos = rng.uniform(0.5, 127.5, (n, 3))
    vel = rng.normal(size=(n, 3))
    samples = kernels.CubicSplineKernel().projection().get_samples()
    for dtype in (np.float32, np.float64):
        xz = pos.astype(dtype, copy=False)[:, ::2]
        vz = vel.astype(dtype, copy=False)[:, 2]
        h, support, unit = (np.broadcast_to(dtype(c), n) for c in (0.3, 0.6, 1))
        measure(
            f"scatter {dtype.__name__}",
            lambda xz=xz, h=h, support=support, vz=vz, unit=unit: _native.scatter_pairs(
                xz, h, support, vz, unit, samples, 2, 1.0, [0.0, 0.0], [1.0, 1.0], [128, 128], [128, 1], 0, 128, threads
            ),
        )
    sim = pynbody.new(dm=n)
    sim["pos"] = SimArray(pos, "kpc")
    sim["vel"] = SimArray(vel, "km s^-1")
    sim["smooth"] = SimArray(np.full(n, 0.3), "kpc")
    sim["mass"] = SimArray(rng.uniform(0.1, 2, n), "Msol")
    grid = (Bin1D("x", 0, 128, 128) @ Bin1D("z", 0, 128, 128))(sim)
    for key in ("vz.disp", "vz.disp@mass"):
        measure(f"xz {key}", lambda key=key: SphRender(grid, wrap=False)[key])
    gadget = (Bin1D("x", -10, 10, 64) @ Bin1D("y", -10, 10, 64))(gas)
    measure("Gadget scatter", lambda: SphRender(gadget, wrap=False)["vz.disp@mass"])


def measurements(snap):
    bins = Bin1D("x", -10, 10, 128) @ Bin1D("y", -10, 10, 128)
    for key in ("vz.p50", "vz.p50@mass"):
        measure("Gadget " + key, lambda key=key: bins(snap)[key])
        measure("query " + key, lambda row, key=key: row[key], lambda: bins(snap))
    from pynbody.array import SimArray

    rng = np.random.default_rng(4902)
    n = 200_000
    sim = pynbody.new(gas=n)
    for field in ("pos", "vel", "mass"):
        del sim[field]
    sim["pos"] = SimArray(rng.uniform(-1, 1, (n, 3)).astype(np.float32), "kpc")
    sim["vel"] = SimArray(rng.normal(size=(n, 3)).astype(np.float32), "km s^-1")
    sim["mass"] = SimArray(rng.uniform(0.5, 1.5, n).astype(np.float32), "Msol")
    sim["smooth"] = SimArray(rng.uniform(0.006, 0.015, n).astype(np.float32), "kpc")
    bins = Bin1D("x", -1, 1, 128) @ Bin1D("y", -1, 1, 128)
    for width in (0.0, 0.1):
        calc = PPVCube(bins, np.linspace(-3.0, 3.0, 17), instrumental_sigma=width)
        measure(f"PPV {width}", lambda calc=calc: calc(sim)["cube"])
    deposit = ParticleDeposit(bins, "vel", method="sph", weight_field="mass")
    measure("deposit", lambda: deposit(sim))
    grid = {
        "axes": tuple("xyz"),
        "edges": (np.arange(25.0),) * 3,
        "values": np.random.default_rng(4901).random((24, 24, 24)),
    }
    measure("projection", lambda: grid_rays.off_axis_projection(grid, [12.0] * 3, [1, 2, 3], 15.0, 17.0, (128, 128)))


snapshot = pynbody.load(str(args.snap))
for column in ("pos", "mass", "vel"):
    snapshot[column]
snapshot.gas["smooth"]
before = signature(tuple(snapshot[key] for key in ("pos", "mass", "vel")) + (snapshot.gas["smooth"],))
gravity(snapshot.gas)
scatter(snapshot.gas)
measurements(snapshot)
assert signature(tuple(snapshot[key] for key in ("pos", "mass", "vel")) + (snapshot.gas["smooth"],)) == before
args.output.write_text(json.dumps(report, indent=2), encoding="utf8")
if args.check:
    old = json.loads(args.check.read_text(encoding="utf8"))
    for key in report["cases"]:
        assert report["cases"][key]["arrays"] == old["cases"][key]["arrays"], key
    assert report["checks"] == old["checks"]
    print("All array signatures match")
