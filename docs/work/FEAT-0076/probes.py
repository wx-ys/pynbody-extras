"""Execute all three pairs of extension answers on the same synthetic inputs.

The class names have round suffixes to keep them separate in this module.
"""

from dataclasses import dataclass

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, Post, PostprocessorBase, PropertyBase
from pynbodyext.properties import PPVCube, PPVSpectrum, ppv_spectrum


@PropertyBase.dataclass
class OppositePairMassBefore(PropertyBase[float]):
    d_kpc: float

    def calculate(self, sim, params=None):
        x = np.asarray(sim["pos"].in_units("kpc"), dtype=float)
        m = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        vz = np.asarray(sim["vel"].in_units("km s^-1"), dtype=float)[:, 2]
        if not np.isfinite(self.d_kpc) or self.d_kpc <= 0:
            raise ValueError("Require a finite positive distance")
        if not all(np.isfinite(a).all() for a in (x, m, vz)) or (m < 0).any():
            raise ValueError("Require finite data and nonnegative masses")
        neg = np.flatnonzero(vz < 0)
        total = 0.0
        for i in np.flatnonzero(vz > 0):
            near = np.linalg.norm(x[neg] - x[i], axis=1) < self.d_kpc
            total += m[i] * m[neg[near]].sum()
        return float(total)


def edge_fraction(cube):
    w = np.asarray(ppv_spectrum(cube), dtype=float)
    total = w.sum()
    if not np.isfinite(total) or total <= 0:
        return np.nan
    return float((w[0] + (w[-1] if w.size > 1 else 0.0)) / total)


@PostprocessorBase.dataclass
class EdgeFraction(PostprocessorBase[float]):
    def process(self, value):
        return edge_fraction(value)


@PropertyBase.dataclass
class OppositePairMassAfter(PropertyBase[float]):
    d_kpc: float

    def calculate(self, sim, params=None):
        d = float(params.d_kpc)
        x = np.asarray(sim["pos"].in_units("kpc"), dtype=float)
        m = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        z = np.asarray(sim["vel"].in_units("km s^-1"), dtype=float)[:, 2]
        if not np.isfinite(d) or d <= 0:
            raise ValueError("Require a finite positive distance")
        if not all(np.isfinite(a).all() for a in (x, m, z)) or (m < 0).any():
            raise ValueError("Require finite fields and nonnegative masses")
        neg = np.flatnonzero(z < 0)
        total = 0.0
        for i in np.flatnonzero(z > 0):
            near = np.linalg.norm(x[neg] - x[i], axis=1) < d
            total += m[i] * m[neg[near]].sum()
        return float(total)


@dataclass(frozen=True)
class OuterFraction(Post):
    name = "outer_fraction"
    family = "ppv"
    version = 1

    def process(self, value):
        w = np.asarray(ppv_spectrum(value), dtype=float)
        total = w.sum()
        if total == 0:
            return np.nan
        return float((w[0] + (w[-1] if w.size > 1 else 0)) / total)


@PropertyBase.dataclass
class OppositePairs(PropertyBase[float]):
    d_kpc: float

    def calculate(self, sim, params=None):
        x = np.asarray(sim["pos"].in_units("kpc"), dtype=float)
        m = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        z = np.asarray(sim["vel"].in_units("km s^-1"), dtype=float)[:, 2]
        d = self.d_kpc
        if not np.isfinite(d) or d < 0 or (m < 0).any():
            raise ValueError("Require finite nonnegative distance and masses")
        if not all(np.isfinite(a).all() for a in (x, m, z)):
            raise ValueError("Nonfinite particle data")
        neg = z < 0
        xn, mn = x[neg], m[neg]
        total = 0.0
        for i in np.flatnonzero(z > 0):
            near = np.linalg.norm(xn - x[i], axis=1) < d
            total += m[i] * mn[near].sum()
        return float(total)


def outer_fraction(saved, edges=None):
    if edges is None:
        w = np.asarray(PPVSpectrum().process(saved), dtype=float)
    else:
        cube = np.asarray(saved, dtype=float)
        if cube.ndim != 3 or np.shape(edges) != (cube.shape[-1] + 1,):
            raise ValueError("Expected one more edge than channels")
        w = cube.sum(axis=(0, 1))
    if not w.size or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Expected finite nonnegative channel weights")
    total = w.sum()
    return float((w[0] + (w[-1] if w.size > 1 else 0)) / total) if total else np.nan


def pair_data():
    sim = pynbody.new(star=6)
    sim["pos"] = SimArray([[x, 0, 0] for x in (0, 0, 1, 2, 0, 9)], "kpc")
    sim["mass"] = SimArray([2.0, 3.0, 7.0, 11.0, 13.0, 17.0], "Msol")
    sim["vel"] = SimArray([[0.0, 0.0, z] for z in (1, -1, -1, -1, 0, 1)], "km s^-1")
    return sim


def cube_data():
    gas = pynbody.new(gas=3)
    gas["pos"] = SimArray([[0.5, 0.5, 0.0]] * 3, "kpc")
    gas["vel"] = SimArray([[0.0, 0.0, z] for z in (-1.0, 0.0, 1.0)], "km s^-1")
    gas["mass"] = SimArray([2.0, 3.0, 5.0], "Msol")
    sky = Bin1D("x", edges=[0, 1]) @ Bin1D("y", edges=[0, 1])
    for edges, expected in (([-2, -0.5, 0.5, 2], 0.7), ([-2, 2], 1.0), ([3, 4], np.nan)):
        yield PPVCube(sky, edges), gas, expected


if __name__ == "__main__":
    for cls in (OppositePairMassBefore, OppositePairMassAfter, OppositePairs):
        for d, expected in [(1.0, 6.0), (2.0, 20.0), (3.0, 42.0)]:
            np.testing.assert_allclose(cls(d_kpc=d)(pair_data()), expected)
        print(cls.__name__, "passed")
    for plan, gas, expected in cube_data():
        cube = plan(gas)
        np.testing.assert_allclose(edge_fraction(cube), expected)
        np.testing.assert_allclose(EdgeFraction(source=plan)(gas), expected)
        np.testing.assert_allclose(OuterFraction().apply(cube), expected)
        np.testing.assert_allclose(outer_fraction(cube), expected)
    np.testing.assert_allclose(outer_fraction([[[2, 3, 5]]], [-2, -0.5, 0.5, 2]), 0.7)
    np.testing.assert_allclose(outer_fraction([[[4]]], [-2, 2]), 1.0)
    print("All PPV reductions passed")
