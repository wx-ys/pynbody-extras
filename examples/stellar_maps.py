"""Compare stellar components in a controlled spiral galaxy."""

import argparse
from pathlib import Path

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext import properties as p, viz


def synthetic_galaxy(n=64000, seed=249):
    """Draw a single snapshot with independent radial and angular structure.

    These positions and velocities illustrate a measurement. They have no
    prescribed pattern lifetime or implied equilibrium distribution function.
    """
    rng = np.random.default_rng(seed)
    row = rng.choice(7, n, p=[0.24, 0.14, 0.08, 0.27, 0.11, 0.10, 0.06])
    _, bar, ring, arms, _, central, counter = (row == i for i in range(7))
    radius = rng.gamma(2.0, 2.8, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    radius[central] = rng.rayleigh(0.84, central.sum())
    radius[counter] = rng.rayleigh(4.6, counter.sum())
    radius[bar] = rng.uniform(0.4, 4.4, bar.sum())
    phi[bar] = 0.48 + np.pi * rng.integers(0, 2, bar.sum()) + rng.normal(0, 0.31 / radius[bar])
    radius[ring] = rng.normal(8.4, 0.21, ring.sum())
    radius[arms] = rng.uniform(4.65, 14.0, arms.sum())
    winding = np.log(radius[arms] / 4.5) / np.tan(np.deg2rad(22))
    phi[arms] = 0.48 + winding + np.pi * rng.integers(0, 2, arms.sum()) + rng.normal(0, 0.063, arms.sum())
    z = rng.normal(0, np.array([0.22, 0.30, 0.13, 0.17, 0.93, 0.84, 0.46])[row])
    c, s = np.cos(phi), np.sin(phi)
    sim = pynbody.new(dm=n // 4, star=n)
    sim["pos"] = SimArray(rng.normal(0, 7.0, (len(sim), 3)), "kpc")
    sim["vel"] = SimArray(np.zeros((len(sim), 3)), "km s^-1")
    sim["mass"] = SimArray(np.full(len(sim), 4e11 / len(sim.dm)), "Msol")
    sim.star["pos"][:] = np.column_stack((radius * c, radius * s, z))
    sim.star["mass"][:] = 4e10 / n
    sim.star["iord"] = rng.permutation(n).astype(np.uint64) + 1
    # Reuse the same spherical reference model to set the velocity scale and
    # measure circularity. No rotating perturbation is assumed here.
    field = p.PotentialExpansion(scale_radius=3.0, nmax=0, lmax=0)(sim)
    force = np.asarray(field.acceleration(sim.star["pos"]))
    vc = np.sqrt(-radius * (force[:, 0] * c + force[:, 1] * s))
    vt = vc * np.array([0.97, 0.65, 0.97, 0.96, 0.73, 0.02, -0.92])[row]
    vr = np.zeros(n)
    vr[bar] = 0.43 * vc[bar] * np.sin(2 * (phi[bar] - 0.48))
    velocity = np.column_stack((vr * c - vt * s, vr * s + vt * c, np.zeros(n)))
    noise = np.array([14, 40, 8, 13, 49, 94, 20])[row]
    sim.star["vel"][:] = velocity + rng.normal(size=(n, 3)) * noise[:, None]
    age = np.clip(rng.normal(np.array([4, 7, 3, 1.5, 8, 10, 9])[row], 0.8), 0.1, 12)
    sim.star["tform"] = SimArray(13.0 - age, "Gyr")
    # Illustrative linear luminosities and metal fractions, independent of any synthesis model.
    columns = {
        "luminosity": SimArray(1e33 * np.asarray(sim.star["mass"]) / (age + 1), "erg s^-1"),
        "metallicity": 0.025 * np.exp(-radius / 9.0) * (1 - age / 30),
    }
    return sim, field, columns


def measure(n=64000):
    """Measure once and reuse the same stellar rows for all views."""
    sim, field, columns = synthetic_galaxy(n)
    stars = p.StellarKinematics(field, axis=(0, 0, 1), formation_field="tform")(sim)
    components = stars.decompose(n_components=7, seed=17, counter_cut=-0.5)
    print("Population masses [Msol]", components.masses(soft=True))
    return components, columns


def figures(components, columns):
    """Render each detector and the phase plane without solving the dynamics again."""
    common = {"width": 30, "resolution": 180, "sigma": 1.3, "soft": True, "time": 13}
    colors = {"cold_disk": (0.21, 0.76, 1.0), "warm_disk": (0.28, 0.91, 0.58), "counter_disk": (1.0, 0.49, 0.85)}
    overview = viz.stellar_overview(components, soft=True, cuts=True, colors=colors, width=30)
    names = ("total", *colors)
    views = {
        key: viz.scene(components).stellar_maps(view=key, components=names, **common) for key in ("face-on", "edge-on")
    }
    comparison = viz.stellar_panels(views, figsize=(14, 7))
    populations = viz.stellar_maps(
        components,
        view=(0, -1, 0.8),
        components=("total", "cold_disk", "warm_disk"),
        columns=columns,
        fields=("luminosity", "velocity", "dispersion", "age", "metallicity"),
        weight="luminosity",
        min_effective=6,
        **common,
    )
    weighted = viz.stellar_panels(populations, figsize=(11, 17))
    joint = viz.stellar_joint(components, ellipses=1.5, colors=colors, marginals=True, bins=120, figsize=(7, 5))
    overlay = viz.stellar_maps(components, components=tuple(colors), colors=colors, **common)
    composite = viz.stellar_rgb(overlay, white=3e8, softening=3e6)
    rgb = viz.panels({"Stellar components": composite}, camera=viz.Camera.from_dict(overlay.camera), figsize=(6, 6))
    ax = next(iter(rgb.axes.values()))
    for name, color in colors.items():
        ax.scatter([], [], color=color, marker="s", label=name.replace("_", " "))
    ax.legend(loc="lower left", frameon=False, labelcolor="white")
    return {"overview": overview, "views": comparison, "populations": weighted, "joint": joint, "overlap": rgb}


def main():
    """Write the figures into a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".cache/stellar-figures"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import matplotlib.pyplot as plt

    for name, grid in figures(*measure()).items():
        path = args.output / f"{name}.png"
        grid.figure.savefig(path, dpi=150)
        plt.close(grid.figure)
        print(path)


if __name__ == "__main__":
    main()
