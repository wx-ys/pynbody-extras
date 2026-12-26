"""Compare gas surface density and illustrative emission in the AGORA AREPO disk.

Run from the repository root with the local test snapshot. This example uses
the real gas positions, masses and velocities. The opacity and velocity colors
are display choices, independent of any calibrated line or dust model.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pynbody
from pynbody.array import SimArray

from pynbodyext.calculate import Bin1D, VolumeData
from pynbodyext.plot.image import ImageData
from pynbodyext.imaging.volume import Camera, RenderResult, TransferFunction

LENGTHS = (36.0, 24.0, 36.0)  # physical kpc
WINDOWS = ((-160, "#339fff"), (0, "#d8e5df"), (160, "#ff5927"))
REFERENCE = "1e7 Msol kpc^-3"


def build_scene(
    path: Path, *, resolution: tuple[int, int, int] = (240, 160, 48), inclination: float = 57.0
) -> tuple[VolumeData, Camera, float]:
    """Use the gas potential minimum and the mass-weighted velocity within 10 kpc."""
    snapshot = pynbody.load(str(path))
    snapshot.physical_units()
    gas = snapshot.gas
    pos = np.asarray(gas["pos"].in_units("kpc"), dtype=float)
    pos = pos - pos[np.argmin(gas["phi"])]
    mass = np.asarray(gas["mass"].in_units("Msol"), dtype=float)
    vel = np.asarray(gas["vel"].in_units("km s^-1"), dtype=float)
    inner = np.linalg.norm(pos, axis=1) < 10
    bulk = np.average(vel[inner], axis=0, weights=mass[inner])

    # Rotate positions and velocities together before CIC deposition. Positive
    # camera z means receding. Keep the original simulation arrays unchanged.
    c, s = np.cos(np.deg2rad(inclination)), np.sin(np.deg2rad(inclination))
    basis = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    sample = pynbody.new(gas=len(gas))
    sample["pos"] = SimArray(pos @ basis.T, "kpc")
    sample["mass"] = SimArray(mass, "Msol")
    sample["vel"] = SimArray((vel - bulk) @ basis.T, "km s^-1")
    x, y, z = (
        Bin1D(k, edges=np.linspace(-span / 2, span / 2, n + 1))
        for k, span, n in zip("xyz", LENGTHS, resolution, strict=True)
    )
    grid = (x @ y @ z)(sample)
    density = grid.queries.deposit("mass", method="cic").density
    velocity = grid.queries.deposit("vz", method="cic", weight_field="mass").values
    volume = VolumeData.from_fields(density=grid[density], vlos=grid[velocity])
    camera = Camera([0, 0, 0], [0, 0, 1], LENGTHS[:2], LENGTHS[2], resolution[:2])
    inside = np.all(np.abs(np.asarray(sample["pos"])) <= np.asarray(LENGTHS) / 2, axis=1)
    return volume, camera, float(mass[inside].sum())


def velocity_transfer(tau10: float, *, velocity="vlos", density="density") -> TransferFunction:
    """Set the illustrative optical depth at a column of 10 solar masses per pc²."""
    transfer = TransferFunction()
    for center, color in WINDOWS:
        transfer = transfer.gaussian(
            velocity,
            center=f"{center} km s^-1",
            sigma="82 km s^-1",
            color=color,
            weight_field=density,
            reference=REFERENCE,
        )
    return transfer.opacity(density, reference=REFERENCE, strength=tau10)


def draw_example(column: ImageData, frame: RenderResult, output: Path, *, inclination: float, tau10: float) -> None:
    """Show both outputs at the same physical scale with fixed display limits."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogFormatterMathtext

    bg, ink, muted = "#10141c", "#f2f4f8", "#bbc5d4"
    fig = Figure(figsize=(12.4, 5.8), facecolor=bg)
    FigureCanvasAgg(fig)
    fig.text(0.055, 0.913, "AGORA    /    Gas disk", color=ink, weight="bold", size=17)
    geometry = f"{inclination:g}° from z     ·     36 × 24 kpc     ·     36 kpc depth"
    fig.text(0.965, 0.916, geometry, ha="right", color=muted, size=11)
    left, right = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.965, top=0.80, bottom=0.19, wspace=0.08)
    density = column.display.draw(
        ax=left, log=True, vmin=1e5, vmax=1e8, cmap="magma", interpolation="bilinear", aspect="equal"
    )
    left.set_facecolor(density.cmap(0.0))
    frame.draw(ax=right, white=5.0, softening=0.03, interpolation="bilinear")
    velocity_title = rf"Velocity layers    ·    $\tau_{{10}} = {tau10:g}$"
    for ax, title in ((left, "Gas surface density"), (right, velocity_title)):
        ax.set_title(title, color=ink, loc="left", size=13, pad=9)
        ax.set_xticks([-15, -10, -5, 0, 5, 10, 15])
        ax.set_yticks([-10, -5, 0, 5, 10])
        ax.tick_params(colors=muted, labelsize=9, length=3)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Horizontal  [kpc]", color=muted, size=10)
    left.set_ylabel("Vertical  [kpc]", color=muted, size=10)
    bar = fig.colorbar(
        density, cax=fig.add_axes([0.058, 0.061, 0.313, 0.017]), orientation="horizontal", format=LogFormatterMathtext()
    )
    bar.ax.tick_params(colors=muted, labelsize=9, length=2, which="both")
    bar.outline.set_visible(False)
    fig.text(0.395, 0.056, r"$M_\odot$ kpc$^{-2}$", color=muted, size=11)
    entries = [
        Line2D([], [], marker="o", linestyle="", markersize=8, color=color, label=f"{v:+d} km/s" if v else "0 km/s")
        for v, color in WINDOWS
    ]
    fig.legend(
        handles=entries,
        loc="center",
        bbox_to_anchor=(0.745, 0.063),
        frameon=False,
        ncol=3,
        handletextpad=0.25,
        labelcolor=muted,
        fontsize=10,
    )
    fig.savefig(output, dpi=160)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("agora-volume.png"))
    parser.add_argument("--inclination", type=float, default=57.0, help="Tilt from the simulation z axis in degrees.")
    parser.add_argument("--tau10", type=float, default=0.45, help="Visual optical depth at 10 Msol/pc².")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".png":
        parser.error("Choose an unused .png output path.")
    transfer = velocity_transfer(args.tau10)
    scene, camera, mass = build_scene(args.snapshot, inclination=args.inclination)
    image = scene.project(camera, field="density")
    frame = scene.render(camera, transfer)
    projected = image.data.sum() * np.prod(image.pixel_size)
    np.testing.assert_allclose(projected, mass, rtol=1e-11)
    print(f"Selected {mass:.9g} Msol. Projected mass residual {projected / mass - 1:+.3e}.")
    draw_example(image, frame, args.output, inclination=args.inclination, tau10=args.tau10)
    print(args.output)


if __name__ == "__main__":
    main()
