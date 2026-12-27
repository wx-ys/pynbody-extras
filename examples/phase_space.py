"""Track stellar cohorts and check a known six-dimensional dilation without files."""

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.properties import MixingHistory, ParticleSample, PhaseSpaceMixing


def measure() -> tuple[MixingHistory, MixingHistory]:
    """Double old velocities, reduce current masses and add a separate cold population."""
    rng = np.random.default_rng(92)
    n, births = 1024, 256
    ids = np.arange(n + births, dtype=np.uint64) + np.uint64(2**63)
    x = rng.normal(size=(len(ids), 3))
    v = 40 * rng.normal(size=x.shape)
    m = rng.uniform(5e4, 1e5, size=len(ids))
    aform = np.where(np.arange(len(ids)) < n, 0.4, 0.8)
    x[n:] *= 0.5
    v[n:] *= 0.25

    def stars(later):
        rows = rng.permutation(len(ids) if later else n)
        sim = pynbody.new(star=len(rows))
        old = (rows < n) & later
        sim["iord"] = ids[rows]
        sim["pos"] = SimArray(x[rows], "kpc")
        sim["vel"] = SimArray(v[rows] * np.where(old, 2, 1)[:, None], "km s^-1")
        sim["mass"] = SimArray(m[rows] * np.where(old, 0.9, 1), "Msol")
        sim["aform"] = aform[rows]
        return sim

    sample = ParticleSample(ids, fields={"mass": "Msol", "aform": "1"})
    timeline = PhaseSpaceMixing({1: sample(stars(False)), 2: sample(stars(True))})
    grid = np.r_[0, 2.0 ** np.arange(-10, 9)]
    old = timeline.measure(grid, formed=(0, 0.5), mass_reference=1)
    newborn = timeline.measure(grid, formed=(0.5, 1), membership="available")
    return old, newborn


if __name__ == "__main__":
    old, newborn = measure()
    # Doubling all three velocities expands the occupied volume eightfold.
    # For constant tracer weights D_late(t) = D_early(8 t). This artificial
    # dilation tests the phase-volume scaling and violates volume conservation.
    np.testing.assert_allclose(old.excess_mass[1, 1:-3], old.excess_mass[0, 4:], rtol=2e-11)
    print("Threshold      Earlier D/M      Later D/M      Newborn D/M")
    for j in range(0, len(old.thresholds), 2):
        print(
            f"{old.thresholds[j]:9.3g} {old.fraction[0, j]:16.5f} {old.fraction[1, j]:14.5f} "
            f"{newborn.fraction[1, j]:16.5f}"
        )
    print("Newborn cohort at the first epoch", newborn.reasons[0])
