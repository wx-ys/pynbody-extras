"""Compare Sibson and DTFE point estimates with mass-preserving maps of a finite AGORA cutout."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from pynbody.array import SimArray

from pynbodyext import viz


def cutout(path):
    """Treat a 2 × 1.4 × 0.8 kpc cutout as a separate finite mass budget."""
    sim = pynbody.load(str(path))
    sim.physical_units()
    center = np.median(np.asarray(sim.s["pos"].in_units("kpc")), axis=0)
    relative = np.asarray(sim.gas["pos"].in_units("kpc")) - center
    half = np.array([1.0, 0.7, 0.4])
    selected = (np.abs(relative) < half).all(axis=1)
    masses = sim.gas["mass"][selected].in_units("Msol")
    mesh = viz.VoronoiData.from_fields(SimArray(relative[selected], "kpc"), mass=masses)
    return viz.scene(mesh), np.array([-half, half]), float(np.sum(masses))


def compare(path, output):
    """Measure both reconstructions in one coordinate system using fixed display scales."""
    scene, bounds, mass = cutout(path)
    width, height, depth = bounds[1] - bounds[0]
    shape = (80, 56, 12)
    edges = tuple(np.linspace(lo, hi, n + 1) for (lo, hi), n in zip(bounds.T, shape, strict=True))
    view = viz.Camera([0, 0, 0], [0, 0, 1], (width, height), depth, shape[:2])
    detector = viz.Camera([0, 0, 0], [0, 0, 1], (width, height), depth, (240, 168))
    ink, soft, mint = "#f4f5fc", "#c0c7da", "#7fe6d5"
    fig = Figure(figsize=(11.2, 8.3), facecolor="#11131f")
    FigureCanvasAgg(fig)
    fig.text(0.045, 0.934, "AGORA    /    Gas density reconstruction", size=19, weight="bold", color=ink)
    fig.text(
        0.045,
        0.887,
        f"Finite cutout     ·     {len(scene.source.sites):,} gas cells     ·     "
        f"2 × 1.4 × 0.8 kpc     ·     {mass:,.0f} solar masses",
        color=mint,
        size=11,
    )
    for col, (method, title) in enumerate([("natural_neighbor", "Sibson natural neighbors"), ("dtfe", "DTFE")]):
        model = scene.interpolate(method=method, mass="mass", bounds=bounds if col == 0 else None)
        point = viz.mesh_slice(model, detector).image
        density = point.data * point.units.ratio("Msol pc^-3")
        grid = viz.resample(model, edges=edges, name="rho")
        column = viz.scene(grid).observe(viz.view(view).integral("rho")).image("rho")
        surface = column.data * column.units.ratio("Msol pc^-2")
        measured = surface.sum() * (width * height * 1e6) / surface.size
        np.testing.assert_allclose(measured, mass, rtol=2e-12, atol=0)
        print(
            method, f"input {mass:.12g} Msol, projected {measured:.12g} Msol, relative error {measured / mass - 1:+.3e}"
        )
        left = 0.045 + 0.394 * col
        fig.text(left, 0.822, title, color=ink, weight="bold", size=12)
        for row, (values, limits) in enumerate([(density, (0.001, 1.0)), (surface, (0.1, 300.0))]):
            bottom = 0.458 - 0.38 * row
            ax = fig.add_axes([left, bottom, 0.37, 0.35])
            image = ax.imshow(values, origin="lower", cmap="magma", norm=LogNorm(*limits), interpolation="nearest")
            ax.set(xticks=[], yticks=[], facecolor="#27314a")
            ax.spines[:].set_color("#394059")
            if col == 1:
                fig.text(0.84, bottom + 0.315, ["Point samples", "Column density"][row], color=ink, size=11)
                fig.text(
                    0.84, bottom + 0.273, [r"$M_\odot$ pc$^{-3}$", r"$M_\odot$ pc$^{-2}$"][row], color=soft, size=11
                )
                cax = fig.add_axes([0.84, bottom + 0.04, 0.013, 0.195])
                bar = fig.colorbar(image, cax=cax)
                bar.outline.set_visible(False)
                cax.tick_params(labelsize=9, colors=soft)
    fig.text(
        0.045,
        0.03,
        "Top    /    central slice at z = 0 kpc         Bottom    /    conserved mass on an 80 × 56 × 12 grid",
        size=10,
        color=soft,
    )
    fig.savefig(output, dpi=135)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.snapshot, args.output)
