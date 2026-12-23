"""Run the two extension answers on synthetic data, outside the blind sessions."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, PostprocessorBase, PropertyBase
from pynbodyext.properties import PPVCube, ppv_spectrum


@PropertyBase.dataclass
class OppositeVzMassPairs(PropertyBase[float]):
    d_kpc: float = 1.0

    def calculate(self, sim, params=None):
        d = float(self.d_kpc)
        x = np.asarray(sim["pos"].in_units("kpc"), dtype=float)
        m = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        vz = np.asarray(sim["vel"].in_units("km s^-1"), dtype=float)[:, 2]
        if not np.isfinite(d) or d <= 0:
            raise ValueError("d_kpc must be finite and positive")
        if not all(np.isfinite(a).all() for a in (x, m, vz)) or (m < 0).any():
            raise ValueError("Require finite inputs and nonnegative mass")
        neg = vz < 0
        xn, mn = x[neg], m[neg]
        total = 0.0
        for i in np.flatnonzero(vz > 0):
            close = np.linalg.norm(xn - x[i], axis=1) < d
            total += m[i] * mn[close].sum()
        return float(total)


def outer_fraction(cube):
    w = np.asarray(ppv_spectrum(cube), dtype=float)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Expected finite, nonnegative channel weights")
    total = w.sum()
    if total == 0:
        return np.nan
    return float((w[0] + (w[-1] if w.size > 1 else 0.0)) / total)


@PostprocessorBase.dataclass
class OuterFraction(PostprocessorBase[float]):
    def process(self, value):
        return outer_fraction(value)


# Round B uses distinct names for the two downstream implementations.
@PropertyBase.dataclass
class OppositePairs(PropertyBase[float]):
    d_kpc: float

    def calculate(self, sim, params=None):
        d = float(self.d_kpc)
        x = np.asarray(sim["pos"].in_units("kpc"), dtype=float)
        m = np.asarray(sim["mass"].in_units("Msol"), dtype=float)
        z = np.asarray(sim["vel"].in_units("km s^-1"), dtype=float)[:, 2]
        if not np.isfinite(d) or d < 0 or (m < 0).any():
            raise ValueError("Require nonnegative distance and masses")
        if not all(np.isfinite(a).all() for a in (x, m, z)):
            raise ValueError("Require finite positions, masses and vertical velocities")
        neg = np.flatnonzero(z < 0)
        total = 0.0
        for i in np.flatnonzero(z > 0):
            near = np.linalg.norm(x[neg] - x[i], axis=1) < d
            total += m[i] * m[neg[near]].sum()
        return float(total)


def outer_fraction_b(cube):
    w = np.asarray(ppv_spectrum(cube), dtype=float)
    total = w.sum()
    if w.ndim != 1 or w.size == 0 or not np.isfinite(total) or total <= 0 or (w < 0).any():
        raise ValueError("Expected finite nonnegative weights with a positive sum")
    return float(w[np.unique([0, w.size - 1])].sum() / total)


@PostprocessorBase.dataclass
class OuterFractionB(PostprocessorBase[float]):
    def process(self, value):
        return outer_fraction_b(value)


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
    for d, expected in [(1.0, 6.0), (2.0, 20.0), (3.0, 42.0)]:
        np.testing.assert_allclose(OppositeVzMassPairs(d_kpc=d)(pair_data()), expected)
    for plan, gas, expected in cube_data():
        np.testing.assert_allclose(outer_fraction(plan(gas)), expected)
        np.testing.assert_allclose(OuterFraction(source=plan)(gas), expected)
    print("Round A passed")
    for d, expected in [(1.0, 6.0), (2.0, 20.0), (3.0, 42.0)]:
        np.testing.assert_allclose(OppositePairs(d_kpc=d)(pair_data()), expected)
    for plan, gas, expected in cube_data():
        cube = plan(gas)
        if np.isnan(expected):
            with np.testing.assert_raises(ValueError):
                outer_fraction_b(cube)
        else:
            np.testing.assert_allclose(outer_fraction_b(cube), expected)
            np.testing.assert_allclose(OuterFractionB(source=plan)(gas), expected)
    print("Round B passed")
