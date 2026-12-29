"""Decompose two synthetic stellar samples in a common mass model and inspect their ID budgets."""

import json

import numpy as np
import pynbody
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext import properties as p
from pynbodyext.calculate import Bin1D, Pipeline, ValueCodec
from pynbodyext.filters import StellarComponent


def galaxy(later: bool) -> SimSnap:
    """Plant orbital coordinates in a monopole fitted to all families.

    These controlled snapshots are a measurement check. The prescribed
    changes do not simulate the equations of motion between snapshots.
    """
    rng = np.random.default_rng(42)
    n = 2400
    row = np.arange(n + 100)
    radius = rng.uniform(0.5, 8.0, len(row))
    azimuth = rng.uniform(0.0, 2 * np.pi, len(row))
    radial = np.column_stack((np.cos(azimuth), np.sin(azimuth), np.zeros(len(row))))
    tangent = np.column_stack((-np.sin(azimuth), np.cos(azimuth), np.zeros(len(row))))
    eps = np.array([0.95, 0.65, -0.86, 0.0])[row % 4] + rng.uniform(-0.025, 0.025, len(row))
    if later:
        eps[:40:4] = 0.2
    members = rng.permutation(row[1:] if later else row[:n])
    sim = pynbody.new(gas=200, dm=800, star=len(members))
    sim["pos"] = SimArray(rng.normal(0, 4, (len(sim), 3)), "kpc")
    sim["mass"] = SimArray(np.full(len(sim), 1.0e8), "Msol")
    sim["vel"] = SimArray(np.zeros((len(sim), 3)), "km s^-1")
    sim.star["pos"][:] = radial[members] * radius[members, None]
    sim.star["mass"][:] = 8e4 if later else 1e5
    sim.star["iord"] = members.astype(np.uint64) + np.uint64(2**63)
    formed = np.where(members >= n, 1.5, 0.5)
    sim.star["tform"] = SimArray(formed, "Gyr")
    sim.star["age"] = SimArray((2 if later else 1) - formed, "Gyr")

    potential = p.PotentialExpansion(scale_radius=2, nmax=0, lmax=0)(sim)
    acceleration = np.asarray(potential.acceleration(sim.star["pos"]))
    vc = np.sqrt(-radius[members] * np.sum(acceleration * radial[members], axis=1))
    # At fixed radius the total speed vc fixes E. Set jz/jc by the tangential fraction.
    velocity = tangent * eps[:, None] + radial * np.sqrt(1 - eps**2)[:, None]
    sim.star["vel"][:] = vc[:, None] * velocity[members]
    return sim


def measure() -> p.ComponentHistory:
    """Share a measured field between classification, a live filter and component profiles."""
    field = p.PotentialExpansion(scale_radius=2, nmax=0, lmax=0)
    stars = p.StellarKinematics(field, axis=(0, 0, 1), formation_field="tform")
    plan = p.StellarDecomposition("circularity", source=stars)
    disk = StellarComponent("disk", source=plan)
    pipeline = Pipeline({"members": plan, "mass": p.ParamSum("mass").filter(disk)})
    early = plan(galaxy(False))
    sim = galaxy(True)
    values = pipeline(sim)
    codec = ValueCodec(portable_only=True)
    late = codec.decode(json.loads(json.dumps(codec.encode(values["members"]))))
    assert late.masses()["disk"] == values["mass"]
    print("Disk age by radius [Gyr]", Bin1D("rxy", edges=[0, 2, 4, 8])(late.select(sim, "disk"))["age.mean@mass"])
    # Only circularity carries the four planted modes in this artificial sample.
    mixture = late.features.decompose(n_components=4, columns=("epsilon",), counter_cut=-0.5)
    print("Mixture expected mass [Msol]", {k: float(v) for k, v in mixture.masses(soft=True).items()})
    return p.component_history({1: early, 2: late}, times_gyr={1: 1.0, 2: 2.0})


if __name__ == "__main__":
    history = measure()
    step = history.intervals[0]
    assert step is not None
    assert len(step.birth_ids) == 100 and len(step.missing_ids) == 1
    assert len(step.ids_for("candidate")) == 9 and not len(step.ids_for("confirmed"))
    np.testing.assert_allclose(step.mass_before.sum(axis=1) + step.missing_mass, history.mass[0])
    np.testing.assert_allclose(step.mass_after.sum(axis=0) + step.entered_mass + step.birth_mass, history.mass[1])
    print("Mass by snapshot [Msol]", history.names, history.mass)
    print("Shared stars by origin and destination", step.count)
