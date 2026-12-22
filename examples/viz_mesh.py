"""Inspect an AGORA Voronoi slice and the corresponding line of sight."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from pynbodyext import viz


def inspect(path: Path, output: Path) -> None:
    """Compare point samples on a physical slice with the underlying gas cells."""
    import pynbody

    sim = pynbody.load(str(path))
    sim.physical_units()
    center = np.median(np.asarray(sim.s["pos"].in_units("kpc")), axis=0)
    gas = viz.VoronoiVolume.from_gas(sim.gas, "rho").with_gradients("rho", neighbors=12)
    camera = viz.Camera(center, (0, 0, 1), 3, 6, 301)
    profile = viz.ray_profile(gas, camera, pixel=(150, 150), fields=["rho"])
    ink, muted, accent = "#f4f5fc", "#bdc3da", "#76f0df"
    fig = Figure(figsize=(12, 7.4), facecolor="#11131f")
    FigureCanvasAgg(fig)
    fig.text(0.06, 0.926, "Gas structure in the AGORA disk", size=20, weight="bold", color=ink)
    fig.text(0.94, 0.929, "3 × 3 kpc   /   stellar median z", color=accent, ha="right", size=11)
    scale = 1e9 / gas["rho"].units.ratio("Msol kpc^-3")
    norm = LogNorm(0.0001, 1.0)
    for i, (method, label) in enumerate(
        (("cell", "Voronoi cells"), ("reconstructed", "Limited gradients"), ("idw", "Inverse distance weighting"))
    ):
        plane = viz.mesh_slice(gas, camera, field="rho", method=method)
        density = plane.image.data / scale
        ax = fig.add_axes((0.06 + i * 0.31, 0.446, 0.26, 0.422))
        im = ax.imshow(density, origin="lower", cmap="magma", norm=norm, interpolation="nearest")
        if method == "cell":
            im.set_data(plane.overlay(im.cmap(norm(density))[..., :3], color="#d4e6ff", alpha=0.38))
        ax.plot(150, 150, "+", color=accent, ms=11, mew=1.6)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set_color("#292f42")
        ax.set_title(label, size=12, color=ink, loc="left", pad=9)
    cax = fig.add_axes((0.345, 0.382, 0.595, 0.017))
    colorbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    colorbar.outline.set_visible(False)
    cax.tick_params(colors=muted, labelsize=9)
    fig.text(0.06, 0.38, r"Gas density  [$M_\odot$ pc$^{-3}$]", color=muted, size=11)
    ax = fig.add_axes((0.10, 0.085, 0.84, 0.18), facecolor="#161a29")
    z = np.asarray(profile.depth) - camera.depth / 2
    edges = np.r_[z - np.asarray(profile.length) / 2, camera.depth / 2]
    ax.stairs(np.asarray(profile.cell_values["rho"]) / scale, edges, label="Cell values", color="#fbb876", lw=1.3)
    ax.scatter(z, np.asarray(profile.samples["rho"]) / scale, label="Reconstructed midpoints", s=14, color=accent)
    ax.set(xlim=(-3, 3), yscale="log")
    ax.set_title(f"Central ray    /    {len(z)} cells", color=ink, loc="left", size=12, pad=9)
    ax.set_xlabel("Offset from the stellar median z [kpc]", color=muted)
    ax.set_ylabel(r"$\rho$  [$M_\odot$ pc$^{-3}$]", color=muted)
    ax.tick_params(colors=muted, labelsize=9)
    ax.spines[:].set_color("#33384a")
    ax.legend(frameon=False, fontsize=9, labelcolor=ink, loc="upper right")
    fig.savefig(output, dpi=130)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inspect(args.snapshot, args.output)
