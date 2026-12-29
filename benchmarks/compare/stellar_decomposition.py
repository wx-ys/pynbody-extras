"""Check circular orbits, EM equivalence and component budgets on a reproducible stellar sample."""

import argparse
from pathlib import Path

from _comparison import load_source, timer


def sample(n):
    """Draw noncircular orbits with known energy, signed and perpendicular angular momentum."""
    import numpy as np
    import pynbody
    from pynbody import units
    from pynbody.array import SimArray

    from pynbodyext.properties import StellarKinematics, fit_potential

    # Integrate dM/M = 2u du with u = r/(r+a) to obtain the Hernquist monopole.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    u = (nodes + 1) / 2
    mass, scale = 1.0e11, 2.0
    field = fit_potential(
        np.outer(scale * u / (1 - u), [1, 0, 0]), mass * u * weights, scale_radius=scale, nmax=0, lmax=0
    )
    rng = np.random.default_rng(731)
    pop = rng.integers(0, 4, n)
    eps = np.array([-0.82, 0.0, 0.65, 0.93])[pop] + rng.uniform(-0.06, 0.06, n)
    jp = np.array([0.12, 0.44, 0.19, 0.06])[pop] + rng.uniform(-0.04, 0.04, n)
    r = np.exp(rng.uniform(np.log(0.1), np.log(40), n))
    phi = rng.uniform(0, 2 * np.pi, n)
    direction = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(n)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(n)))
    v = np.sqrt(1.0 - eps**2 - jp**2)[:, None] * direction + eps[:, None] * tangent
    v[:, 2] = jp
    vc = np.sqrt(units.G.in_units("kpc km^2 s^-2 Msol^-1") * mass * r) / (scale + r)
    sim = pynbody.new(star=n)
    sim["iord"] = rng.permutation(n).astype(np.uint64) + np.uint64(2**63)
    sim["mass"] = SimArray(rng.uniform(1e4, 1e5, n), "Msol")
    sim["pos"] = SimArray(direction * r[:, None], "kpc")
    sim["vel"] = SimArray(v * vc[:, None], "km s^-1")
    return sim, StellarKinematics(field, axis=(0, 0, 1)), eps, jp, r * vc


def compare_em(features, measure):
    """Compare two ways of evaluating the same weighted Gaussian updates."""
    import numpy as np

    from pynbodyext.kernels import _gaussian_em as em
    from pynbodyext.kernels._stellar_mixture import mixture_options

    x = np.column_stack((features.epsilon, features.jp_over_jc, features.energy_fraction))
    x -= x.mean(axis=0)
    w = np.asarray(features.mass)
    w = w / w.max()
    options = mixture_options(4)

    def solve(cached):
        table = em.design(x, options["regularization"]) if cached else None
        return em.fit(x, w, table, 4, np.random.default_rng(571), options)

    ref = measure("EM centered", lambda: solve(False))
    fast = measure("EM moments", lambda: solve(True))
    for name in ("means", "priors", "covariance", "iterations", "log_likelihood"):
        np.testing.assert_allclose(fast[name], ref[name], atol=1e-9, rtol=1e-9, err_msg=name)
    p, q = (em.posterior(x, model, options["batch_size"]) for model in (ref, fast))
    np.testing.assert_allclose(p, q, atol=1e-8)
    print("Maximum posterior difference", np.max(np.abs(p - q)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=20000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--auto", action="store_true", help="Also search all default Gaussian counts.")
    args = parser.parse_args()
    if args.repeats < 1 or args.particles < 100:
        parser.error("Use at least 100 particles and one repeat.")
    load_source(args.source, (), threads=1)
    import numpy as np

    sim, calc, eps, jp, jc = sample(args.particles)
    timings = {}
    measure = timer(timings, args.repeats)
    stars = measure("field and features", lambda: calc(sim))
    assert stars.valid.all()
    residual = np.max(np.abs(np.asarray(stars.jc) / jc - 1))
    print("Maximum relative jc error", residual)
    assert residual < 2e-6
    np.testing.assert_allclose(stars.epsilon, eps, atol=2e-6, rtol=0)
    np.testing.assert_allclose(stars.jp_over_jc, jp, atol=2e-6, rtol=0)
    compare_em(stars, measure)
    for method in ("circularity", "poles", "abadi", "jehistogram", "zana", "gmm"):
        k = 4 if method == "gmm" else None
        result = measure(method, lambda name=method, count=k: stars.decompose(name, n_components=count, weight="mass"))
        for soft in (False, True):
            total = sum(float(v) for v in result.masses(soft=soft).values())
            np.testing.assert_allclose(total, float(stars.mass.sum()), rtol=1e-10)
    if args.auto:
        result = measure("gmm automatic", stars.decompose)
        print("Selected count", result.model["n_components"], "warnings", result.warnings)
    print("EM time ratio", np.median(timings["ms_EM centered"]) / np.median(timings["ms_EM moments"]))


if __name__ == "__main__":
    main()
