"""Compare a smoothed AGORA grid, a replayed Voronoi column and linear RGB post-processing."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from pynbodyext.calculate import CalculatorBase
from pynbodyext.properties import Camera, VoronoiMeasurement

if __package__:
    from .render_volume import LENGTHS, build_scene, velocity_transfer
else:
    from render_volume import LENGTHS, build_scene, velocity_transfer


def draw_comparison(snapshot: Path, output: Path) -> None:
    """Match the potential minimum, inclination, field of view and path length of all three panels."""
    inclination = 57.0
    grid, view, _ = build_scene(snapshot, inclination=inclination)
    smooth = grid.smooth("300 pc", field="density").project(view, field="density")
    bands = grid.render(view, velocity_transfer(0.45)).multiband()
    obs = bands.psf(fwhm="450 pc").expose({"R": 1.1, "G": 1.0, "B": 1.1})

    # The CIC example rotates the gas. Rotate the camera instead to keep
    # the Voronoi generators in their native physical coordinate system.
    sim = pynbody.load(str(snapshot))
    sim.physical_units()
    gas = sim.gas
    center = gas["pos"].in_units("kpc")[np.argmin(gas["phi"])]
    c, s = np.cos(np.deg2rad(inclination)), np.sin(np.deg2rad(inclination))
    camera = Camera(center, (0, -s, c), LENGTHS[:2], LENGTHS[2], view.resolution, north=(0, c, s))
    plan = VoronoiMeasurement("rho").project(camera)
    voronoi = CalculatorBase.from_key(plan.signature_key)(gas)
    for image in (voronoi, obs["R"]):
        np.testing.assert_allclose(image.x_edges, smooth.x_edges)
        np.testing.assert_allclose(image.y_edges, smooth.y_edges)

    fig = Figure(figsize=(13.5, 4.55), facecolor="#101923")
    FigureCanvasAgg(fig)
    ink, muted = "#f1f5f7", "#b8c8d7"
    fig.text(0.026, 0.907, "AGORA   /   Gas in the inclined disk", color=ink, size=17, weight="bold")
    fig.text(0.97, 0.91, "57° inclination    ·    36 × 24 kpc    ·    36 kpc depth", color=muted, size=10, ha="right")
    axes = [fig.add_axes((0.026 + 0.321 * i, 0.192, 0.307, 0.61)) for i in range(3)]
    extent = (-18, 18, -12, 12)
    for ax, image in zip(axes[:2], (smooth, voronoi), strict=True):
        density = image.data * image.units.ratio("Msol pc^-2")
        palette = ax.imshow(density, extent=extent, origin="lower", cmap="magma", norm=LogNorm(0.03, 100, clip=True))
    axes[2].imshow(obs.to_rgb(white=4, softening=0.03), extent=extent, origin="lower")
    for ax, title in zip(
        axes,
        ("CIC column   /   σ = 300 pc", "Voronoi column   /   direct rays", "Velocity RGB   /   PSF FWHM = 450 pc"),
        strict=True,
    ):
        ax.set_title(title, color=ink, size=10.5, loc="left", pad=8)
        ax.set_axis_off()
        ax.plot([-16, -11], [-10, -10], lw=2, color="white", solid_capstyle="butt")
        ax.text(-13.5, -9.2, "5 kpc", color="white", size=8, ha="center")
    bar = fig.colorbar(palette, cax=fig.add_axes((0.026, 0.128, 0.628, 0.021)), orientation="horizontal")
    bar.ax.tick_params(colors=muted, labelsize=8)
    bar.outline.set_visible(False)
    bar.set_label(r"Gas surface density   [$M_\odot\ \mathrm{pc}^{-2}$]", color=ink, fontsize=9, labelpad=2)
    fig.text(0.668, 0.118, "Receding", color="#ff9879", size=10)
    fig.text(0.975, 0.118, "Approaching", color="#66bfff", size=10, ha="right")
    fig.text(0.668, 0.058, "Illustrative velocity colours and gas opacity", color=muted, size=9)
    fig.savefig(output, dpi=144)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("agora-posts.png"))
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".png":
        parser.error("Choose an unused .png output path.")
    draw_comparison(args.snapshot, args.output)
    print(args.output)
