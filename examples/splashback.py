"""Measure a density feature and then a separate set of known first apocentres.

Run from the repository root with uv run --no-sync python examples/splashback.py.
The two independent controls have deliberately different length scales.
"""

import numpy as np
import pynbody
from pynbody import units
from pynbody.array import SimArray
from scipy.integrate import quad

from pynbodyext.calculate import Bin1D
from pynbodyext.filters import FamilyFilter
from pynbodyext.properties import ParticleSample, particle_trajectories, splashback_events, splashback_radius


def profile_example():
    """Place the integrated mass of a smooth model in each radial shell."""

    def density(r):
        inner = 3.2e5 * np.exp(-2 / 0.18 * ((r / 20) ** 0.18 - 1) - (r**3 - 20**3) / (3 * 110**3))
        return inner + 100 * (r / 100) ** -1.45 + 12

    edges = np.geomspace(7, 440, 75)
    mass = [quad(lambda r: 4 * np.pi * r**2 * density(r), a, b)[0] for a, b in zip(edges[:-1], edges[1:], strict=True)]
    per_shell = 256
    sim = pynbody.new(dm=per_shell * len(mass))
    sim["pos"].units = "kpc"
    sim["pos"][:, 0] = np.repeat(np.sqrt(edges[:-1] * edges[1:]), per_shell)
    sim["mass"] = SimArray(np.repeat(mass, per_shell) / per_shell, "Msol")

    shells = Bin1D("r", edges=edges)
    options = {"search_kpc": (75, 255), "coverage_kpc": (7, 440), "resamples": 64, "seed": 7}
    local_plan = shells.profile.post.density_steepening(**options).filter(FamilyFilter("dm"))
    local = local_plan(sim)
    saved = shells(sim.dm).profile.select("mass.density", "count", "mass.disp", "measure")
    fitted = saved.post.density_steepening(method="truncated", background=12, **options)
    assert local.status == fitted.status == "ok"
    np.testing.assert_allclose(fitted.r_trunc, 110, rtol=1e-4)
    np.testing.assert_allclose(local.radius, fitted.radius, rtol=0.02)
    print("Local and fitted slope minima [kpc]", float(local.radius), float(fitted.radius))
    print("Inner truncation scale [kpc]", float(fitted.r_trunc))


def orbit_example():
    """Sample eccentric two-Gyr orbits with a common semimajor axis of ten kpc."""
    axes = np.vstack((np.eye(3), -np.eye(3)))
    major = np.repeat(axes, 24, axis=0)
    minor = np.roll(major, 1, axis=1)
    e = np.linspace(0.52, 0.76, len(major))
    ids = np.arange(len(e))
    sample = ParticleSample(ids).filter(FamilyFilter("dm"))
    ages = dict(enumerate(np.arange(67) / 24))
    centers = {k: np.array([98 + 3 * t, 10, 20]) for k, t in ages.items()}
    frames = {}
    for k, t in ages.items():
        mean = np.pi * (t - 1)
        anomaly = np.full_like(e, mean)
        for _ in range(12):
            anomaly -= (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
        c, s = np.cos(anomaly), np.sin(anomaly)
        offset = 10 * ((c - e)[:, None] * major + (np.sqrt(1 - e**2) * s)[:, None] * minor)
        # Proper velocities here are already relative to the moving halo centre.
        speed = 10 * np.pi / (1 - e * c)
        velocity = speed[:, None] * (-s[:, None] * major + (np.sqrt(1 - e**2) * c)[:, None] * minor)
        sim = pynbody.new(dm=len(e))
        order = np.roll(ids, k)
        sim["iord"] = ids[order]
        sim["pos"] = SimArray((offset[order] + centers[k]) % 100, "kpc")
        sim["vel"] = SimArray(velocity[order], "kpc Gyr^-1")
        frames[k] = sample(sim)

    tracks = particle_trajectories(frames)
    events = splashback_events(
        tracks,
        10,
        times_gyr=ages,
        centers_kpc=centers,
        boxsize_kpc=100,
        coverage_kpc=20,
        velocity_frame="proper",
        max_step_gyr=0.05,
    )
    np.testing.assert_allclose(events.apocentre_radius, 10 * (1 + e), rtol=1e-6)
    masks = events.masks(66, ids=sim.dm["iord"])
    assert masks["orbiting"].all()
    print("Orbiting particles at the final output", len(sim.dm[masks["orbiting"]]))

    # Constant point mass and a monotone clock give zero logarithmic mass growth.
    mass = np.pi**2 * 10**3 / units.G.in_units("kpc^3 Gyr^-2 Msol^-1")
    summary = splashback_radius(
        events,
        48,
        masses_msol=dict.fromkeys(ages, mass),
        scale_factors={k: np.exp(0.1 * (t - 3)) for k, t in ages.items()},
        directions=axes,
        percentile=75,
        resamples=256,
        seed=9,
    )
    assert summary.status == summary.growth_status == "ok" and summary.gamma == 0
    np.testing.assert_allclose(summary.sector_count, 24)
    print("First-apocentre P75 and bootstrap interval [kpc]", float(summary.radius), np.asarray(summary.interval))
    print("Directional P75 [kpc]", np.asarray(summary.sector_radius))
    print("Volume-equivalent radius [kpc]", float(summary.volume_radius))


if __name__ == "__main__":
    profile_example()
    orbit_example()
