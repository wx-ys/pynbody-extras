"""Time stellar maps and rendering separately from the original measurement and fit."""

import argparse
from pathlib import Path

from _comparison import load_source, timer
from stellar_decomposition import sample


def run(n, repeats, resolution):
    """Compare maps and a complete figure for one fixed synthetic measurement."""
    import matplotlib.pyplot as plt
    import numpy as np

    from pynbodyext import viz

    sim, measure, *_ = sample(n)
    parts = measure(sim).decompose(n_components=4, restarts=1, seed=17, counter_cut=-0.5)
    print(f"{len(parts.ids)} stars, {resolution} columns, {repeats} repeats")
    options = {"width": 40, "resolution": resolution, "sigma": 1.2}
    timed = timer({}, repeats)

    def check_budget(observation):
        total = observation.image("total.mass").data
        others = sum(observation.image(f"{k}.mass").data for k in (*parts.names, "unclassified"))
        inside = float(observation["mass_budget"]["total"][1])
        np.testing.assert_allclose(total.sum(), inside, rtol=1e-12)
        residual = np.abs(total - others).sum() / inside
        if not residual < 1e-12:
            raise AssertionError(f"Mass closure residual {residual}")
        print(f"  relative map residual {residual:.3e}")

    def moments():
        return viz.stellar_maps(
            parts, view="edge-on", fields=("mass", "velocity", "dispersion"), soft=True, min_effective=5, **options
        )

    def render():
        grid = viz.stellar_overview(parts, soft=True, **options)
        try:
            grid.figure.canvas.draw()
        finally:
            plt.close(grid.figure)

    check_budget(timed("hard mass", lambda: viz.stellar_maps(parts, fields="mass", **options)))
    check_budget(timed("soft mass", lambda: viz.stellar_maps(parts, fields="mass", soft=True, **options)))
    check_budget(timed("soft mass and moments", moments))
    timed("orbital plane", lambda: viz.stellar_phase(parts, "epsilon", "energy_fraction", bins=128))
    timed("overview with drawing", render)


def main():
    """Run on a single thread and exclude the cost of writing image files."""
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    if args.particles < 100 or args.repeats < 1 or args.resolution < 2:
        parser.error("Use at least 100 stars, one repeat and two pixels per axis.")
    os.environ["MPLBACKEND"] = "Agg"
    load_source(Path.cwd(), (), threads=1)
    run(args.particles, args.repeats, args.resolution)


if __name__ == "__main__":
    main()
