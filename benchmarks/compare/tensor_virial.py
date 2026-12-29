"""Measure tensor reductions, validate a linear tide and compare live and reused forces."""

import argparse
from pathlib import Path

from _comparison import load_source, timer


def arrays(n, measure):
    """Check an independent outer-product sum and the mass-centred tidal identity."""
    import numpy as np

    from pynbodyext.kernels.virial import moment
    from pynbodyext.properties import tensor_virial

    rng = np.random.default_rng(389)
    x = rng.normal(size=(n, 3)) * [3.0, 1.0, 0.4]
    v = rng.normal(size=(n, 3)) + np.cross([0, 0, 1.5], x)
    m = rng.uniform(1.0, 2.0, n)
    tide = np.array([[0.2, 0.3, -0.7], [0.3, -0.5, 0.4], [-0.7, 0.4, 0.3]])
    fields = {"core": -x, "environment": x @ tide.T + [10.0, 20.0, 30.0]}

    def outer():
        products = x[:, :, None] * v[:, None, :]
        products *= m[:, None, None]
        total = products.sum(axis=0)
        return (total + total.T) * 0.5

    reference = measure("outer products", outer)
    blocked = measure("blocked moment", lambda: moment(x, v, m))
    np.testing.assert_allclose(blocked, reference, atol=1.0e-11 * n, rtol=1.0e-11)
    result = measure("two supplied fields", lambda: tensor_virial(x, v, m, fields, independent_sources=True))
    r = x - np.average(x, axis=0, weights=m)
    u = v - np.average(v, axis=0, weights=m)
    inertia = np.einsum("n,ni,nj->ij", m, r, r)
    rate = np.einsum("n,ni,nj->ij", m, r, u)
    kinetic = np.einsum("n,ni,nj->ij", m, u, u)
    expected = (inertia @ tide.T + tide @ inertia) / 2
    for measured, direct in (
        (result.I, inertia),
        (result.I_dot, rate + rate.T),
        (result.K, 0.5 * kinetic),
        (result.W[0], -inertia),
        (result.W[1], expected),
        (result.residual, kinetic - inertia + expected),
    ):
        np.testing.assert_allclose(np.asarray(measured), direct, rtol=1.0e-11, atol=1.0e-11 * n)
    return x, v, m


def forces(x, v, m, targets, measure):
    """Time a shared tree solve independently of the detached postprocessing step."""
    import numpy as np
    import pynbody
    from pynbody.array import SimArray

    from pynbodyext.properties import GravitationalTorque, TensorVirial, VirialResult

    sim = pynbody.new(star=targets, dm=len(m) - targets, order="star,dm")
    sim["pos"] = SimArray(x, "kpc")
    sim["vel"] = SimArray(v, "km s^-1")
    sim["mass"] = SimArray(m, "Msol")
    sim["iord"] = np.arange(len(sim))
    settings = {"target": "star", "softening": 0.05, "threads": 1, "id_field": "iord"}
    torque = GravitationalTorque(**settings)
    live = TensorVirial(**settings)
    tracked = measure("tracked torque", lambda: torque(sim))
    reused = measure("reuse accelerations", lambda: VirialResult.from_torque(tracked))
    streamed = measure("streamed tree", lambda: live(sim))
    for key in ("I", "I_dot", "K", "W", "residual"):
        np.testing.assert_allclose(streamed[key], reused[key], rtol=1.0e-12, atol=1.0e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--particles", type=int, default=100_000)
    parser.add_argument("--targets", type=int, default=0, help="Positive enables the native tree comparison.")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.particles < 2 or args.repeats < 1 or not 0 <= args.targets < args.particles:
        parser.error("Require particles >= 2, repeats >= 1 and 0 <= targets < particles")
    load_source(args.source, (), threads=1)
    results = {}
    measure = timer(results, args.repeats)
    x, v, m = arrays(args.particles, measure)
    if args.targets:
        forces(x, v, m, args.targets, measure)


if __name__ == "__main__":
    main()
