"""Measure two displaced density ridges and test flow through a Gaussian cylinder.

Run from the repository root. Add --convergence to measure localization
errors for an inclined, noisy tube at three resolutions.
"""

import argparse

import numpy as np
from pynbody.array import SimArray

from pynbodyext.properties import (
    filament_distance,
    filament_history,
    filament_profile,
    filament_skeleton,
    filament_transport,
    match_filaments,
)


def component_check(graphs, densities, grid, x, y, z):
    """Compare component mass rates on the same moving branch at two radii."""
    history = filament_history(graphs, reference=0, tolerance=0.75)
    if np.any(history["branch"] < 0):
        raise ValueError("The displaced cylinder must have a unique counterpart.")
    # The known translation is prescribed independently of branch matching.
    drift = SimArray([0.5, 0.0, 0.0], "kpc Gyr^-1")
    reference = {}

    def velocity(radius_x, radial, axial):
        flow = np.stack((-radial * radius_x, -radial * y, axial + 0 * z), axis=-1) + np.asarray(drift)
        return {**grid, "values": SimArray(flow, "kpc Gyr^-1")}

    for i, snap in enumerate(history["snapshots"]):
        radius_x = x - 0.5 * snap

        for radius in (1.0, 2.0):
            rates = []
            # The third flow is the mass-weighted mean of the two components.
            for fraction, inward, speed in ((0.25, 1.0, 4.0), (0.75, 0.5, 1.5), (1.0, 0.625, 2.125)):
                density = {**grid, "density": fraction * densities[snap]["density"]}
                q = filament_transport(
                    graphs[snap],
                    velocity(radius_x, inward, speed),
                    density,
                    radius,
                    branch=int(history["branch"][i]),
                    reverse=bool(history["reversed"][i]),
                    surface_velocity=drift,
                )
                assert all(np.allclose(q[k]["mass"]["coverage"], 1) for k in ("disk", "side"))
                rates.append(
                    np.stack([np.asarray(q[k]["mass"]["net"].in_units("Msol Gyr^-1")) for k in ("disk", "side")])
                )
            np.testing.assert_allclose(rates[0] + rates[1], rates[2], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rates[2], reference.setdefault(radius, rates[2]), rtol=1e-12, atol=1e-12)
            print(
                f"Output {snap}, R = {radius:g} kpc, component sum {rates[2][0, 0]:+.3f} axial, {rates[2][1].sum():+.3f} lateral Msol/Gyr"
            )


def cylinder():
    """Recover a one-kpc Gaussian above a uniform background in a linear flow."""
    edges = np.linspace(-5.125, 5.125, 42)
    centres = (edges[1:] + edges[:-1]) / 2
    x, y, z = np.meshgrid(centres, centres, centres, indexing="ij")
    grid = {"axes": tuple("xyz"), "edges": (edges,) * 3}

    def tracer(offset):
        rho = 1.0 + 4.0 * np.exp(-((x - offset) ** 2 + y**2) / 2)
        return {**grid, "density": SimArray(rho, "Msol kpc^-3")}

    def spine(field):
        return filament_skeleton(field, 2.0, method="ridge", scales=[0.5, 0.75, 1.0], min_length=1.0)

    gas = tracer(0)
    velocity = {**grid, "values": SimArray(np.stack([-x, -y, 2 + 0 * z], axis=-1), "kpc Gyr^-1")}
    temperature = {**grid, "values": SimArray(1e4 + 500 * z, "K")}
    g = spine(gas)
    displaced = tracer(0.5)
    other = spine(displaced)
    match = match_filaments(g, other, tolerance=0.75)
    assert match["mutual"].tolist() == [True]
    np.testing.assert_allclose(match["offset"], [[0.5, 0, 0]], atol=1e-9)

    profile = filament_profile(g, np.linspace(0, 2, 33), density=gas, background=1, fields={"T": temperature})
    np.testing.assert_allclose(profile["width"], 2 * np.sqrt(2 * np.log(2)), rtol=0.01)
    np.testing.assert_allclose(profile["axis"]["T"], 1e4 + 500 * centres)
    # The measured line mass includes the uniform background.
    line_mass = 4 * np.pi + 8 * np.pi * (1 - np.exp(-2))
    np.testing.assert_allclose(profile["line_mass"], line_mass, rtol=0.01)

    rates = filament_transport(g, velocity, gas, radius=2, radial_bins=32, azimuths=64)
    axial = rates["disk"]["mass"]["net"].in_units("Msol Gyr^-1")
    lateral = rates["side"]["mass"]["net"].in_units("Msol Gyr^-1")
    np.testing.assert_allclose(axial, 2 * line_mass, rtol=0.01)
    # At radius 2 the outward speed is -2. Integrate along the 10 kpc branch.
    np.testing.assert_allclose(lateral.sum(), -2 * (1 + 4 * np.exp(-2)) * 4 * np.pi * 10, rtol=0.01)
    print(f"Tracer separation {float(match['distance'][0]):.3f} kpc")
    print(f"Width {float(np.median(profile['width'])):.3f} kpc")
    print(f"Axial rate through one disk {float(axial[0]):+.3f} Msol/Gyr")
    print(f"Lateral rate over the whole branch {float(lateral.sum()):+.3f} Msol/Gyr")
    component_check({0: g, 1: other}, {0: gas, 1: displaced}, grid, x, y, z)


def localization_error(n, noise):
    """Median distance of central axis probes to the closest extracted segment."""
    e = np.linspace(-10, 10, n + 1)
    x = (e[1:] + e[:-1]) / 2
    direction = np.array([1.0, 0.3, 0.7])
    direction /= np.linalg.norm(direction)
    shift = np.array([0.136, -0.043, 0.163])
    p = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1) - shift
    r2 = np.sum(p * p, axis=-1) - (p @ direction) ** 2
    density = np.exp(-r2 / 2) + np.random.default_rng(32).normal(0, noise, size=r2.shape)
    g = filament_skeleton(
        {"axes": tuple("xyz"), "edges": (e,) * 3, "density": density},
        0.15,
        method="ridge",
        scales=[0.75, 1, 1.4],
        min_length=0.5,
        min_response=0.15,
    )
    probes = np.linspace(-6, 6, 101)[:, None] * direction + shift
    return float(np.median(filament_distance(g, probes)["distance"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--convergence", action="store_true", help="also compare three grid resolutions")
    args = parser.parse_args()
    cylinder()
    if args.convergence:
        print("cells/axis   clean (kpc)   noisy (kpc)")
        for size in (32, 64, 96):
            print(f"{size:10d}  {localization_error(size, 0):12.4f}  {localization_error(size, 0.1):12.4f}")
