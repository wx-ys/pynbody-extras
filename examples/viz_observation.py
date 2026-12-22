"""Observe the AGORA gas disk, save its maps and linear RGB, then plot the reopened result.

Run `uv run --no-sync python examples/viz_observation.py --output agora-observation`
from the repository root with the local AGORA snapshot and the `store` extra.
Choose a new directory for each run. Retain the SQLite file and its arrays
directory together at their original paths.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure

from pynbodyext import Database, viz
from pynbodyext.calculate import CalculatorBase

if __package__:
    from .render_volume import REFERENCE, WINDOWS
else:
    from render_volume import REFERENCE, WINDOWS

PSF = "450 pc"


def velocity_colours() -> viz.TransferFunction:
    """Use gas density and the simulation-frame y velocity in three illustrative emission layers."""
    transfer = viz.TransferFunction()
    for velocity, colour in WINDOWS:
        transfer = transfer.gaussian(
            "vy",
            center=f"{velocity} km s^-1",
            sigma="82 km s^-1",
            color=colour,
            weight_field="rho",
            reference=REFERENCE,
        )
    return transfer.opacity("rho", reference=REFERENCE, strength=0.15)


def draw(result: viz.Observation, output: Path) -> None:
    """Use common sky coordinates and stretch the RGB channels only for display."""
    density = result.image("column")
    velocity = result.image("velocity")
    rgb = result.bands.psf(fwhm=PSF).to_rgb(white=6, softening=0.08)
    extent = (density.x_edges[0], density.x_edges[-1], density.y_edges[0], density.y_edges[-1])
    fig = Figure(figsize=(14.4, 4.45), facecolor="#101923")
    FigureCanvasAgg(fig)
    ink, muted = "#f1f5f7", "#b8c8d7"
    fig.text(0.025, 0.9, "AGORA   /   Edge-on gas disk", color=ink, size=17, weight="bold")
    fig.text(
        0.975, 0.91, "Voronoi rays along +y    ·    30 × 15 kpc    ·    32 kpc depth", color=muted, size=10, ha="right"
    )
    columns = (0.025, 0.347, 0.669)
    axes = [fig.add_axes((left, 0.282, 0.306, 0.496)) for left in columns]
    gas = axes[0].imshow(
        density.data * pynbody.units.Unit(density.units).ratio("Msol pc^-2"),
        extent=extent,
        origin="lower",
        cmap="magma",
        norm=LogNorm(0.1, 200, clip=True),
    )
    motion = axes[1].imshow(
        velocity.data * pynbody.units.Unit(velocity.units).ratio("km s^-1"),
        extent=extent,
        origin="lower",
        cmap="RdBu_r",
        vmin=-220,
        vmax=220,
    )
    axes[2].imshow(rgb, extent=extent, origin="lower")
    titles = ("Gas surface density", "Mass-weighted line-of-sight velocity", f"Velocity RGB   /   PSF FWHM = {PSF}")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, color=ink, size=11, loc="left", pad=8)
        ax.set_axis_off()
    axes[2].plot([-13.5, -8.5], [-6, -6], lw=2, color=ink, solid_capstyle="butt")
    axes[2].text(-11, -5.4, "5 kpc", color=ink, size=8, ha="center")
    for left, scale, label in zip(columns[:2], (gas, motion), (r"$M_\odot$ pc$^{-2}$", r"km s$^{-1}$"), strict=True):
        bar = fig.colorbar(scale, cax=fig.add_axes((left, 0.196, 0.306, 0.02)), orientation="horizontal")
        bar.ax.tick_params(colors=muted, labelsize=8)
        bar.outline.set_visible(False)
        bar.set_label(label, color=ink, fontsize=9, labelpad=2)
    fig.text(0.669, 0.185, "Approaching", color="#66bfff", size=10)
    fig.text(0.975, 0.185, "Receding", color="#ff9879", size=10, ha="right")
    fig.text(0.669, 0.091, "Illustrative emission colours and gas opacity", color=muted, size=9)
    fig.savefig(output, dpi=144)


def run_example(snapshot: Path, output: Path, *, resolution: tuple[int, int] = (288, 144)) -> None:
    """Store one observation. Validate both replayed ImagePost branches against the reopened arrays."""
    if not snapshot.is_file():
        raise FileNotFoundError(snapshot)
    output.mkdir(parents=True, exist_ok=False)
    sim = pynbody.load(str(snapshot))
    sim.physical_units()
    gas = sim.gas
    center = gas["pos"].in_units("kpc")[np.argmin(gas["phi"])]
    camera = viz.Camera(center, (0, 1, 0), (30, 15), 32, resolution, north=(0, 0, 1))
    request = (
        viz.view(camera)
        .integral("rho", name="column")
        .mean("vy", weight="rho", name="velocity")
        .render(velocity_colours())
    )
    # All gas generators participate. A spatial preselection would change the tessellation.
    plan = viz.scene(viz.VoronoiMeasurement(("rho", "vy"))).observe(request)
    database = output / "analysis.sqlite"
    arrays = output / "arrays"
    with Database(database, codec=viz.HDF5Storage(arrays, threshold_bytes=0)) as db:
        ref = plan.run(gas).save(db, name="edge_on")

    # Replay the two image recipes together so they share their upstream observation.
    column = plan.image("column").psf(fwhm=PSF).post.gini()
    red = plan.band("R").psf(fwhm=PSF).post.gini()
    metrics = CalculatorBase.from_key((column & red).signature_key)(gas)
    del gas, sim
    with Database(database, codec=viz.HDF5Storage(arrays), read_only=True) as db:
        hit = db.observations.filter(field="column", band="R", storage="hdf5").one()
        assert hit.ref.record_ref == ref
        result = viz.load(db, hit.ref)
    direct = [image.psf(fwhm=PSF).gini() for image in (result.image("column"), result.band("R"))]
    np.testing.assert_allclose(metrics, direct)
    print(f"After a {PSF} PSF, Gini is {direct[0]:.4f} for the gas column and {direct[1]:.4f} for the red band.")
    draw(result, output / "observation.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("agora-observation"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    run_example(args.snapshot, args.output)
    print(args.output / "observation.png")
