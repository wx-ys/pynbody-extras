"""Analytic stellar orbits with known normalized phase coordinates."""

import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.analysis.potential import fit_potential
from pynbodyext.analysis.stellar import StellarFeatures

GM = units.G.in_units("kpc km^2 s^-2 Msol^-1") * 1e11


def field():
    # Hernquist density quadrature fixes the monopole mass independently of the targets.
    t, weight = np.polynomial.legendre.leggauss(16)
    u = (t + 1) / 2
    return fit_potential(np.outer(2 * u / (1 - u), [1, 0, 0]), 1e11 * u * weight, scale_radius=2, nmax=0, lmax=0)


def tracers(epsilon, radii=2.0, polar=0.0, *, seed=10):
    """Set the total speed to vc and distribute it between three mutually orthogonal directions."""
    eps, r, jp = np.broadcast_arrays(np.atleast_1d(epsilon), radii, polar)
    n = len(eps)
    sim = pynbody.new(star=n)
    phi = np.random.default_rng(seed).uniform(-np.pi, np.pi, n)
    direction = np.column_stack((np.cos(phi), np.sin(phi), np.zeros(n)))
    tangent = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(n)))
    speed = np.sqrt(GM * r) / (r + 2)
    radial = np.sqrt(np.maximum(0.0, 1 - eps**2 - jp**2))
    velocity = radial[:, None] * direction + eps[:, None] * tangent
    velocity[:, 2] = jp
    sim["pos"] = SimArray(direction * r[:, None], "kpc")
    sim["vel"] = SimArray(velocity * speed[:, None], "km s^-1")
    sim["mass"] = SimArray(np.ones(n) * 2.0, "Msol")
    sim["iord"] = np.arange(n, dtype=np.uint64) + 2**63 + 5
    return sim


def measured(eps, energy=-0.6, polar=0.2, mass=1.0):
    # Isolate classification from the orbit solver, including exact threshold values.
    eps, en, jp, m = np.broadcast_arrays(np.asarray(eps, float), energy, polar, mass)
    return StellarFeatures(
        ids=np.arange(len(eps), dtype=np.uint64) + 2**63 + 500,
        valid=np.ones(len(eps), bool),
        mass=SimArray(m.copy(), "Msol"),
        epsilon=eps.copy(),
        energy_fraction=en.copy(),
        jp_over_jc=jp.copy(),
        warnings=(),
        id_field="iord",
        formation=None,
        formation_kind="time",
        axis=np.array([0.0, 0.0, 1.0]),
        energy_scale=SimArray(1.0, "km^2 s^-2"),
    )


def planted(n=240):
    rng = np.random.default_rng(491)
    means = np.array(
        [[-0.81, 0.08, -0.64], [0.0, 0.24, -0.9], [0.13, 0.44, -0.37], [0.69, 0.15, -0.48], [0.93, 0.05, -0.55]]
    )
    x = np.repeat(means, n, axis=0) + rng.normal(0, [0.016, 0.012, 0.021], (n * len(means), 3))
    x[:, 1] += 0.35 * (x[:, 0] - np.repeat(means[:, 0], n))
    return measured(x[:, 0], x[:, 2], x[:, 1]), x, means
