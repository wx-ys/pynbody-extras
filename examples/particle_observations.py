"""Compare gas colours, joint particle emission and finite SPH measurements on a synthetic disc.

Run from the repository root with the uv-managed Python. Use --serve for an
RGB worker on stdin/stdout. The server exposes only the gas and a temperature cut.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from pynbody.array import SimArray

from pynbodyext import viz


def populations():
    """Build illustrative cold arms, diffuse gas and a concentrated stellar component."""
    rng = np.random.default_rng(78)
    n = 7000
    radius = rng.gamma(2, 1.65, n)
    cold = rng.random(n) < 0.58
    arm = 3.8 * np.log1p(radius) + rng.integers(0, 2, n) * np.pi
    angle = np.where(cold, arm + rng.normal(0, 0.14, n), rng.uniform(0, 2 * np.pi, n))
    z = rng.normal(size=n) * np.where(cold, 0.09, 0.6)
    pos = np.column_stack((radius * np.cos(angle), radius * np.sin(angle), z))
    temp = 10 ** rng.normal(np.where(cold, 4.2, 6.5), 0.24)
    h = np.where(cold, 0.12, 0.32) * (1 + radius / 10)
    mass = rng.lognormal(np.log(2e4), 0.5, n)
    gas = {
        "pos": SimArray(pos, "kpc"),
        "mass": SimArray(mass, "Msol"),
        "smooth": SimArray(h, "kpc"),
        "temp": SimArray(temp, "K"),
        "rho": SimArray(mass / h**3, "Msol kpc^-3"),
    }
    stars = {"pos": pos[::4] * 0.82, "mass": mass[::4] * 1.4}
    return gas, stars


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("particle-observations.png"))
    parser.add_argument("--resolution", type=int, default=192)
    args = parser.parse_args()
    gas, stars = populations()
    gas_rgb = viz.particles(
        gas,
        smooth="smooth",
        color="temp",
        color_unit="K",
        scale="log",
        limits=(1e4, 1e7),
        cmap=[[0.04, 0.25, 1], [0.05, 0.88, 1], [1, 0.74, 0.29], [1, 0.15, 0.05]],
    )
    if args.serve:
        viz.serve_particles(gas_rgb, filters=("temp",))
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cam = viz.Camera((0, 0, 0), (0, 0.55, 1), 18, 12, args.resolution)
    scene = viz.scene(gas).sph(fields=("temp",))
    request = viz.view(cam).integral("rho", name="column").mean("temp", weight="rho", name="temperature")
    obs = scene.observe(request)
    joint = gas_rgb.add(stars, intensity="mass", color=(1, 0.85, 0.59))
    display = {"min_radius_px": 0.85, "exposure": 4.0e-7}
    panels = viz.panels(
        {
            "gas": gas_rgb.image(cam, **display),
            "joint": joint.image(cam, **display),
            "column": obs.image("column"),
            "temperature": obs.image("temperature"),
        },
        camera=cam,
        ncols=2,
        figsize=(11, 9),
        styles={
            "column": {"cmap": "magma", "norm": "log", "vmin": 1e3, "vmax": 1e7, "bad": "0.86"},
            "temperature": {"cmap": "inferno", "norm": "log", "vmin": 1e4, "vmax": 1e7, "bad": "0.86"},
        },
    )
    for field, label in [
        ("gas", "Colour by particle temperature"),
        ("joint", "Gas and stellar tracers"),
        ("column", "Gas surface density"),
        ("temperature", "Mass-weighted gas temperature"),
    ]:
        panels[field].ax.set_title(label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    panels.figure.savefig(args.output, dpi=145, bbox_inches="tight")
    plt.close(panels.figure)


if __name__ == "__main__":
    main()
