"""Compare interpolation of a unit periodic point correction and its gradient."""

from itertools import combinations_with_replacement
from time import perf_counter

import numpy as np


def pair(bare, ref, points):
    # Subtract the central pair in the nearest chart. The central
    # grid point itself stores just the finite regular remainder.
    rows = np.where((points == 0.0).all(axis=1), 0, -1)
    x = bare.evaluate(points, source_indices=rows)
    y = ref.evaluate(points, source_indices=rows)
    a = np.column_stack((x.potential, x.acceleration))
    b = np.column_stack((y.potential, y.acceleration))
    return a, b


def table(bare, ref, n):
    wedge = np.array(list(combinations_with_replacement(range(n + 1), 3)))
    wedge = wedge[np.lexsort(wedge.T)]
    a, b = pair(bare, ref, wedge / (2 * n))
    packed = b - a
    # Determine the map back to each component of the vector in a
    # full octant. No extra solves are needed for the permutations.
    ijk = np.moveaxis(np.indices((n + 1,) * 3), 0, -1)
    i, j, k = np.sort(ijk, axis=-1).T
    idx = (i + j * (j + 1) // 2 + k * (k + 1) * (k + 2) // 6).T
    assert np.array_equal(wedge[idx], np.sort(ijk, axis=-1))
    data = packed[idx]
    inverse = np.argsort(ijk, axis=-1).argsort(axis=-1)
    data[..., 1:] = np.take_along_axis(data[..., 1:], inverse, axis=-1)
    return data, len(wedge)


def weights(x, order, n):
    t = np.abs(x) * (2 * n)
    b = np.clip(np.floor(t).astype(int) - (order - 1) // 2, 0, n - order)
    t -= b
    w = np.ones((*x.shape, order + 1))
    d = np.zeros_like(w)
    # Tensor Lagrange basis with an analytic derivative in each direction.
    for i in range(order + 1):
        for j in range(order + 1):
            if i == j:
                continue
            d[..., i] = (w[..., i] + (t - j) * d[..., i]) / (i - j)
            w[..., i] *= (t - j) / (i - j)
    return b, w, d * (2 * n)


def gather(x, data, order):
    n = data.shape[0] - 1
    ind, w, d = weights(x, order, n)
    assert np.allclose(w.sum(-1), 1.0)
    assert np.allclose(d.sum(-1), 0.0)
    v = np.zeros((len(x), 4))
    a = np.zeros_like(x)
    for i, j, k in np.ndindex((order + 1,) * 3):
        q = data[ind[:, 0] + i, ind[:, 1] + j, ind[:, 2] + k]
        u = w[:, 0, i]
        t = w[:, 1, j]
        r = w[:, 2, k]
        v += (u * t * r)[:, None] * q
        a[:, 0] -= d[:, 0, i] * t * r * q[:, 0]
        a[:, 1] -= u * d[:, 1, j] * r * q[:, 0]
        a[:, 2] -= u * t * d[:, 2, k] * q[:, 0]
    v[:, 1:] *= np.sign(x)
    return v, a * np.sign(x)


def norm(x):
    return np.linalg.norm(x, axis=1)


def stats(x):
    return dict(zip(("p50", "p95", "p99", "max"), np.quantile(x, [0.5, 0.95, 0.99, 1]).tolist(), strict=True))


def run():
    """Check volume probes, normal forces on a face and exact symmetry zeros."""
    from pynbodyext.gravity import Gravity

    g = Gravity(np.zeros((1, 3)), [1.0])
    ref = g.prepare("ewald", box_size=1.0, tolerance=1.0e-13, threads=4, block_size=1024)
    bare = g.prepare("direct", threads=1)
    rng = np.random.default_rng(72181)
    x = rng.uniform(-0.5, 0.5, (4096, 3))
    face = rng.uniform(-0.5, 0.5, (1024, 3))
    face[:, 0] = 0.5
    null = np.array([[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 0.5, 0.5]])
    probes = np.vstack([x, face, null])
    first = slice(0, len(x))
    edge = slice(len(x), -len(null))
    src, exact = pair(bare, ref, probes)
    corrected = exact - src
    for n in (8, 16, 32, 64):
        start = perf_counter()
        field, count = table(bare, ref, n)
        elapsed = perf_counter() - start
        for p in (1, 3, 5):
            v, a = gather(probes, field, p)
            row = {
                "intervals": n,
                "degree": p,
                "samples": count,
                "build_s": elapsed,
                "octant_bytes": field.nbytes,
                "potential": stats(abs(v[first, 0] - corrected[first, 0])),
                "force": stats(norm(v[first, 1:] - corrected[first, 1:])),
                "derivative": stats(norm(a[first] - corrected[first, 1:])),
                "gradient_residual": stats(norm(a[first] - v[first, 1:])),
                "face_normal": stats(abs(v[edge, 1] + src[edge, 1])),
                "face_derivative": stats(abs(a[edge, 0] + src[edge, 1])),
                "zero_force": norm(v[-3:, 1:] + src[-3:, 1:]).tolist(),
                "zero_derivative": norm(a[-3:] + src[-3:, 1:]).tolist(),
            }
            if p >= 3 and n == 32:
                h = 1.0e-7
                fd = np.column_stack(
                    [
                        -(gather(x + delta, field, p)[0][:, 0] - gather(x - delta, field, p)[0][:, 0]) / (2 * h)
                        for delta in np.eye(3) * h
                    ]
                )
                # Stencil changes at grid planes. Compare only interiors.
                away = (abs(x * 2 * n - np.round(x * 2 * n)) > 2 * n * h).all(axis=1)
                np.testing.assert_allclose(fd[away], a[first][away], rtol=3e-7, atol=2e-7)
            yield row
