"""Separate a known velocity change, orbital phase and a changed reference mass."""

import json

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext import properties as p
from pynbodyext.calculate import Pipeline, ValueCodec


def resonant_phase(reference, track, harmonic):
    """Follow a candidate angle in an aligned frozen reference, in radians.

    Return (time, orbit) phase traces. Drop any orbit with an undefined
    required angle or a cadence that fails a conservative frequency check.
    An approximate reference can still miss fast changes between samples.
    """
    k = np.asarray(harmonic)
    if k.shape != (3,) or k.dtype.kind not in "iu" or not k.any():
        raise ValueError("Supply a nonzero integer triple in radial, azimuthal, vertical order.")
    use = k != 0
    shape = track.position.shape
    a = p.orbital_actions(reference, track.position.reshape(-1, 3), track.velocity.reshape(-1, 3))
    theta = np.asarray(a.angles).reshape(shape)[..., use]
    rates = np.asarray(a.frequencies.in_units("Myr^-1")).reshape(shape)[..., use]
    t = np.asarray(track.time.in_units("Myr"))
    speed = float(track.pattern_speed.in_units("Myr^-1"))
    pattern = float(track.phase.in_units("rad")) + speed * t
    # The track stores inertial coordinates. Subtract the pattern exactly once.
    phase = theta @ k[use] - k[1] * pattern[:, None]
    bound = np.abs(rates) @ np.abs(k[use].astype(float)) + abs(k[1] * speed)
    valid = (a.valid.reshape(shape[:2]) & np.isfinite(phase)).all(axis=0)
    valid &= np.abs(np.diff(t)).max() * bound.max(axis=0) < np.pi
    phase[:, ~valid] = np.nan
    return SimArray(np.unwrap(phase, axis=0), "rad")


def observe(model, ids, position, velocity, center, bulk, later=False):
    """Put a centred sample into a moving chart, then share a single stellar measurement."""
    sim = pynbody.new(star=len(ids))
    sim["iord"] = ids
    sim["mass"] = SimArray(np.full(len(ids), 9e4 if later else 1e5), "Msol")
    sim["pos"] = SimArray(position + center, "kpc")
    sim["vel"] = SimArray(velocity + bulk, "km s^-1")
    sim["tform"] = SimArray(np.where(ids == 100, 4.125, 1.0 + (ids % 3)), "Gyr")
    k = p.StellarKinematics(model, center=center, bulk_velocity=bulk, axis=(0, 0, 1), formation_field="tform")
    graph = Pipeline({"stars": k, "actions": p.OrbitalActions(source=k), "guide": p.GuidingCentre(source=k)})
    out = graph(sim)
    np.testing.assert_array_equal(out["actions"].ids, ids)
    np.testing.assert_allclose(out["actions"].jphi, out["guide"].lz)
    return out["stars"]


def measure():
    """Follow 32 stars for 250 Myr and intervene on just four at the final time."""
    field = p.isochrone_potential(1e11, 3, vertical_scale=1)
    ids = np.arange(32)
    rng = np.random.default_rng(137)
    x = np.column_stack((rng.uniform(3, 9, 32), np.zeros(32), rng.uniform(-1, 1, 32)))
    v = np.column_stack((rng.uniform(-40, 40, 32), rng.uniform(85, 140, 32), rng.uniform(10, 40, 32)))
    v[0, 1] *= -1
    track = field.integrate(x, v, dt=1, steps=250, method="dop853", rtol=1e-11)
    first = observe(field, ids, x, v, [8, 3, 0], [0, 15, 0])
    # Add 12 km/s in the direction of positive azimuth after integration.
    y, w = np.asarray(track.position[-1]).copy(), np.asarray(track.velocity[-1]).copy()
    tangent = np.cross([0, 0, 1], y[:4])
    w[:4] += 12 * tangent / np.linalg.norm(tangent, axis=1)[:, None]
    # One star leaves the selection and a newly born star enters it.
    y[-1], w[-1] = [4, 0, 0.2], [0, 130, 15]
    ids[-1] = 100
    order = rng.permutation(len(ids))
    later = observe(
        p.isochrone_potential(1.15e11, 3, vertical_scale=1),
        ids[order],
        y[order],
        w[order],
        [11, 0, 1],
        [10, 5, 0],
        later=True,
    )
    h = p.radial_migration(
        {10: first, 11: later}, times_gyr={10: 4, 11: 4.25}, reference=10, edges=[0, 2, 3, 4, 5, 6, 8, 15]
    )
    codec = ValueCodec(portable_only=True)
    return codec.decode(json.loads(json.dumps(codec.encode(h))))


if __name__ == "__main__":
    history = measure()
    step = history.compare(10, 11)
    control = step.shared_ids >= 4
    assert step.missing_ids.tolist() == [31] and step.birth_ids.tolist() == [100]
    for name in ("guiding_radius", "lz", "jr", "jz"):
        np.testing.assert_allclose(step.delta(name)[control], 0, atol=2e-6)
    assert (step.delta("lz")[~control] > 0).all()
    assert (step.delta("guiding_radius", "potential_effect")[control] < 0).all()
    assert abs(step.exchange().residual) < 1e-4
    split = step.contributions()
    np.testing.assert_allclose(split.second_moment.sum(), split.total_rms**2, rtol=1e-12)
    age = history.cohorts("age", [0, 1, 2, 4])
    print("Shares of in-range destinations by starting guiding-radius bin")
    print(step.matrix().probability("mass_before"))
    print("RMS change by age in kpc", [step.budget(ids=group).guiding_radius.rms for group in age.groups])
    print("Contributions to the mean radius change in kpc", split.terms, split.mean)
