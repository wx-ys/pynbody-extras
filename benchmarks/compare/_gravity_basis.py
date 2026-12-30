"""Compare a single isolated expansion in Cartesian and spherical bases.

Wall times cover these array operations only. The experiment measures
storage and truncation independently of native tree traversal or scheduling.
Requires scipy.special.sph_harm_y (SciPy >= 1.15).
"""

from math import comb
from statistics import median
from time import perf_counter

import numpy as np
from scipy.special import sph_harm_y


def indices(p):
    for d in range(p + 1):
        for i in range(d + 1):
            for j in range(d - i + 1):
                yield i, j, d - i - j


def cart_moments(p, x, m):
    key = list(indices(p))
    powers = np.arange(p + 1)
    a = x.T[:, None, :] ** powers[None, :, None]
    return key, np.array([m @ (a[0, i] * a[1, j] * a[2, k]) for i, j, k in key])


def cart_sink(y, source):
    # Coefficients of (r^2 - 2 y.z + z^2)^(-1/2), from differentiating
    # in the scalar multiplying z. Derivatives come from the same series.
    key, moments = source
    r2 = np.sum(y * y, axis=1)
    b = np.empty((len(key), len(y)))
    b[0] = 1 / np.sqrt(r2)
    index = {a: i for i, a in enumerate(key)}
    acc = np.zeros_like(y)
    for j, ijk in enumerate(key[1:], 1):
        d = sum(ijk)
        first = np.zeros(len(y))
        second = np.zeros(len(y))
        lower = []
        for axis in range(3):
            if ijk[axis]:
                h = list(ijk)
                h[axis] -= 1
                i = index[tuple(h)]
                lower.append((axis, i))
                first += b[i] * y[:, axis]
                if h[axis]:
                    h[axis] -= 1
                    second += b[index[tuple(h)]]
        b[j] = ((2 * d - 1) * first - (d - 1) * second) / (d * r2)
        for axis, i in lower:
            acc[:, axis] -= ijk[axis] * moments[i] * b[j]
    return -(moments @ b), acc


def polar(x):
    r = np.linalg.norm(x, axis=1)
    return r, np.arctan2(np.hypot(x[:, 0], x[:, 1]), x[:, 2]), np.arctan2(x[:, 1], x[:, 0])


def harmonic_moments(p, x, m):
    a, b = np.tril_indices(p + 1)
    ell, s = a[:, None], b[:, None]
    r, t, f = polar(x)
    coefficients = (np.conj(sph_harm_y(ell, s, t, f)) * r**ell) @ m
    # Store positive m only. The real field has a conjugate partner.
    return ell, s, coefficients[:, None] * (4 * np.pi / (2 * ell + 1)) * np.where(s == 0, 1, 2)


def harmonic_sink(p, y, source):
    ell, s, c = source
    r, t, f = polar(y)
    Y, dY = sph_harm_y(ell, s, t, f, diff_n=1)
    w = c / r ** (ell + 1)
    v = -(w * Y).sum(0).real
    # Total degree p in the source offset and the local displacement
    # leaves at most p-1 in the force.
    w[ell[:, 0] == p] = 0.0
    w /= r
    radial = -((ell + 1) * w * Y).sum(0).real
    polar_angle = (w * dY[..., 0]).sum(0).real
    # The sampled directions have no polar-axis points.
    azimuth = (w * dY[..., 1]).sum(0).real / np.sin(t)
    er = y / r[:, None]
    et = np.column_stack([np.cos(t) * np.cos(f), np.cos(t) * np.sin(f), -np.sin(t)])
    ef = np.column_stack([-np.sin(f), np.cos(f), np.zeros(len(t))])
    return v, er * radial[:, None] + et * polar_angle[:, None] + ef * azimuth[:, None]


def timed(call, *args):
    times = []
    for i in range(4):
        t = perf_counter()
        v = call(*args)
        dt = perf_counter() - t
        if i:
            times.append(dt)
    return v, median(times)


def run():
    """Compare both bases with direct forces and the compiled lower orders."""
    from pynbodyext.gravity import Gravity

    rng = np.random.default_rng(67132)
    x = rng.normal(size=(1024, 3))
    x /= np.linalg.norm(x, axis=1)[:, None]
    m = rng.lognormal(0.0, 1.0, len(x))
    m /= m.sum()
    x -= m @ x
    x /= np.max(np.linalg.norm(x, axis=1))
    directions = rng.normal(size=(128, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = np.array([0.25, 0.5, 0.7, 0.9])
    y = np.vstack([directions / t for t in radii])
    g = Gravity(x, m)
    ref = g.solve(y, method="direct", threads=1)
    for p in (2, 3, 4, 5, 8, 12, 16, 24):
        cart, t1 = timed(cart_moments, p, x, m)
        (v, a), t2 = timed(cart_sink, y, cart)
        harm, t3 = timed(harmonic_moments, p, x, m)
        (w, b), t4 = timed(harmonic_sink, p, y, harm)
        if p <= 5:
            f = g.prepare("fmm", multipole_order=p, theta=0.95, threads=1)
            for j in range(10):
                r = f.evaluate(y[j : j + 1])
                assert r.diagnostics["m2l"] == 1 and r.diagnostics["p2p"] == 0
                np.testing.assert_allclose(r.potential[0], v[j], rtol=5e-13, atol=5e-15)
                np.testing.assert_allclose(r.acceleration[0], a[j], rtol=5e-13, atol=5e-15)
        for j, ratio in enumerate(radii):
            rows = slice(j * len(directions), (j + 1) * len(directions))

            def rel(value, truth, rows=rows):
                mag = np.linalg.norm(truth[rows], axis=1)
                delta = np.linalg.norm((value - truth)[rows], axis=1)
                return float(np.quantile(delta / mag, 0.99))

            row = {
                "order": p,
                "radius_ratio": float(ratio),
                "cart_terms": comb(p + 3, 3),
                "harmonic_real_terms": (p + 1) ** 2,
                "cart_p2m_s": t1,
                "cart_query_s": t2,
                "harmonic_p2m_s": t3,
                "harmonic_query_s": t4,
                "cart_relative": rel(a, ref.acceleration),
                "harmonic_relative": rel(b, ref.acceleration),
                "disagreement": rel(a, b),
                "max_potential_disagreement": float(abs(v[rows] - w[rows]).max()),
            }
            if p <= 5:
                assert row["disagreement"] < 2e-13 and row["max_potential_disagreement"] < 1e-13
            yield row
