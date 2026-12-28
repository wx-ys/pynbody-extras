"""Run independent Gadget and grid checks from a checkout with a built extension."""

import math
import sys
from pathlib import Path

import numpy as np
import pynbody

sys.path.insert(0, str(Path.cwd()))
from pynbodyext import _native as lib

assert Path(lib.__file__).resolve().parent == Path.cwd() / "pynbodyext"


def check_tree(rng):
    # Use rescaled Gadget gas particles so both softening regimes occur.
    snap = pynbody.load("testdata/gadget1.snap")
    x = np.asarray(snap.gas["pos"][::41], dtype=np.float64)
    m = np.asarray(snap.gas["mass"][::41], dtype=np.float64)
    x = (x - x.mean(0)) / x.std()
    m = m / m.mean()
    q = rng.normal(size=(1099, 3))
    dist = q[:20, None, :] - x
    r2 = (dist**2).sum(axis=2)
    small = rng.uniform(0.001, 0.01, len(x))
    large = rng.uniform(4.0, 16.0, len(x))
    count = 0
    for kind in (0, 1):
        for order in (0, 3, 5):
            tree = lib.Octree(x, m, 8, order, None, kind)
            for h in (small, large, small, None):
                tree.set_softenings(h)
                ref = lib.Octree(x, m, 8, order, h, kind)
                for name in (
                    "compute_accelerations",
                    "compute_potentials",
                    "accelerations_at_points",
                    "potentials_at_points",
                ):
                    args = (q, 0.7) if name.endswith("points") else (0.7,)
                    modified = getattr(tree, name)(*args, 4)
                    fresh = getattr(ref, name)(*args, 1)
                    assert modified.tobytes() == fresh.tobytes(), (kind, order, name)
                    count += 1
                if kind == 0 and order == 3:
                    inv = (r2 + (h**2 if h is not None else 0)) ** (-0.5)
                    phi = -np.sum(m * inv, axis=1)
                    g = -np.sum((m * inv**3)[:, :, None] * dist, axis=1)
                    for name, expected in [("potentials_at_points", phi), ("accelerations_at_points", g)]:
                        actual = getattr(tree, name)(q[:20], 0.0, 1)
                        scale = np.max(np.abs(expected))
                        err = np.max(np.abs(actual - expected)) / scale
                        print(name, err, flush=True)
                        assert err < 1e-13
    print("Gravity", len(x), count, flush=True)


def check_scatter(rng):
    # Enumerate all cells and compare physical intervals directly, without
    # converting particle coordinates or kernel extents into grid indices.
    pairs = cases = 0
    for d in (2, 3):
        for _ in range(100):
            dims = rng.integers(2, 8, d).tolist()
            widths = 2.0 ** rng.integers(-3, 4, d)
            origins = -np.array(dims) * widths / 2
            ns = 6
            pos = rng.integers(-50, 50, (ns, d)) * widths / 8
            h = np.array([2.0**31, 2.0**65, 2.0**80, 0.25, 1.0, 4.0])
            pos[2, -1] = 8 * h[2]
            ids = np.arange(ns, dtype=float)
            factor = np.arange(1.0, ns + 1)
            table = np.arange(32.0, 0.0, -1)
            strides = [int(math.prod(dims[i + 1 :])) for i in range(d)]
            lo = int(rng.integers(0, dims[0] - 1))
            hi = int(rng.integers(lo + 1, dims[0] + 1))
            out = lib.scatter_pairs(
                pos, h, 2 * h, ids, factor, table, d, 0.5, origins, widths, dims, strides, lo, hi, 4
            )
            expected = []
            for i in range(ns):
                for cell in np.ndindex(hi - lo, *dims[1:]):
                    j = np.array(cell)
                    j[0] += lo
                    start = origins + j * widths
                    if not np.all((start < pos[i] + 2 * h[i]) & (start + widths > pos[i] - 2 * h[i])):
                        continue
                    delta = start + widths / 2 - pos[i]
                    # The reference samples distance, then squares the rounded
                    # ratio. Cancelling the square root can move a table edge.
                    ratio = np.sqrt((delta**2).sum()) / h[i]
                    k = int(ratio * ratio / 4 * len(table))
                    w = (table[k] if k < len(table) else 0.0) / h[i] ** d * 0.5 * factor[i]
                    expected.append((np.ravel_multi_index(cell, (hi - lo, *dims[1:])), ids[i], w))
            np.testing.assert_array_equal(np.stack(out, axis=1), np.array(expected))
            pairs += len(expected)
            cases += 1
    print("Scatter", cases, pairs, flush=True)


if __name__ == "__main__":
    rng = np.random.default_rng(23)
    check_tree(rng)
    check_scatter(rng)
