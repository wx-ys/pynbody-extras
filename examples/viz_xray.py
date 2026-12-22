"""Project diffuse gas in a cosmological AREPO snapshot through a local yt APEC v3 table."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, proton_mass

from pynbodyext import viz
from pynbodyext.properties import apec_band_table, inspect_arepo, iter_arepo_particles
from pynbodyext.util.arrays import lengths_in_kpc, scalar_in_units

BANDS = {"very_soft": (0.2, 0.5), "soft": (0.5, 2.0), "hard": (2.0, 8.0)}


def read_gas(snapshot, center, width):
    """Collect all generators that could contribute to a cube of the given width in kpc."""
    center = lengths_in_kpc(center)
    width = scalar_in_units(width, "kpc", "width")
    fields = (
        "Coordinates",
        "Density",
        "InternalEnergy",
        "ElectronAbundance",
        "GFM_Metallicity",
        "StarFormationRate",
        "Masses",
    )
    info = inspect_arepo(snapshot, fields=fields)
    radius = 2 * width
    if not 0 < radius < info.boxsize_kpc / 2:
        raise ValueError("Choose a positive cube width below one quarter of the physical box size.")
    blocks = list(iter_arepo_particles(snapshot, fields=fields, center=center, radius=radius))
    gas = {k: np.concatenate([np.asarray(block[k], dtype=float) for block in blocks]) for k in fields}
    xyz = gas["Coordinates"] - center
    xyz -= info.boxsize_kpc * np.rint(xyz / info.boxsize_kpc)
    if np.linalg.norm(xyz, axis=1).min(initial=np.inf) + np.sqrt(3) * width >= radius:
        raise ValueError("Insufficient generator coverage around the requested center.")
    # Use the same H/He mixture in the ideal gas relation and the H number density.
    xh = 0.76
    xe = gas["ElectronAbundance"]
    mu = 4 / (1 + 3 * xh + 4 * xh * xe)
    temp = (2 / 3) * gas["InternalEnergy"] * 1e6 * mu * proton_mass / Boltzmann
    nh = gas["Density"] * (1.989e33 / 3.085678e21**3) * xh / (1000 * proton_mass)
    sfr = gas["StarFormationRate"]
    if not np.isfinite(sfr).all() or np.any(sfr < 0):
        raise ValueError("Expected finite nonnegative star formation rates.")
    source = {
        "sites": xyz,
        "temperature": temp,
        "hydrogen_density": nh,
        "electron_density": xe * nh,
        "metallicity": gas["GFM_Metallicity"] / 0.0127,
        "include": sfr == 0,
    }
    return info, source, gas


def project(snapshot, table_path, *, center, width=22, resolution=401, normal=(0, 0, 1), north=None):
    """Return calibrated observer-frame maps. Keep cold and star-forming cells in the mesh."""
    info, source, _ = read_gas(snapshot, center, width)
    redshift = 1 / info.a - 1
    table = apec_band_table(table_path, bands=BANDS, redshift=redshift)
    camera = viz.Camera((0, 0, 0), normal, width, width, resolution, north=north)
    maps = viz.xray_maps(camera, table=table, bounds="zero", **source)
    print(f"{maps.valid.sum()} of {maps.valid.size} generators are eligible for APEC emission.")
    return maps


def draw(maps: viz.XRayMaps, output: Path) -> None:
    """Plot intensities per square arcminute, displaying three decades below each peak."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 6.7), facecolor="#101924")
    fig.subplots_adjust(left=0.055, right=0.985, top=0.785, bottom=0.065, wspace=0.19)
    fig.suptitle("Diffuse gas   /   APEC surface brightness", fontsize=18, y=0.963, color="white", weight="bold")
    fig.text(
        0.5,
        0.872,
        "Independent log scales   ·   Unabsorbed emission   ·   Non-star-forming gas",
        ha="center",
        color="#bfd3df",
        size=11,
    )
    for ax, (name, limits) in zip(axes, maps.limits_keV.items(), strict=True):
        image = maps.energy[name]
        data = image.data * (np.pi / 10800) ** 2
        peak = np.nanmax(data)
        ax.set_facecolor("#101924")
        ax.set_title(f"{limits[0]:g} – {limits[1]:g} keV", color="white")
        ax.set_aspect("equal")
        ax.tick_params(colors="white")
        ax.set_xlabel("Horizontal [kpc]", color="white")
        if ax is axes[0]:
            ax.set_ylabel("Vertical [kpc]", color="white")
        if peak > 0:
            artist = ax.pcolormesh(
                image.x_edges, image.y_edges, data, cmap="inferno", norm=LogNorm(peak * 1e-3, peak, clip=True)
            )
            bar = fig.colorbar(artist, ax=ax, orientation="horizontal", pad=0.15, fraction=0.065, aspect=28)
            bar.set_label(r"erg s$^{-1}$ cm$^{-2}$ arcmin$^{-2}$", color="white")
            bar.ax.tick_params(colors="white", which="both")
        else:
            ax.set_xlim(image.x_edges[[0, -1]])
            ax.set_ylim(image.y_edges[[0, -1]])
            ax.text(0.5, 0.5, "No band emission", transform=ax.transAxes, ha="center", color="white")
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("table", type=Path, help="Local apec_emissivity_v3.h5")
    parser.add_argument("--center", type=float, nargs=3, required=True, help="Absolute physical kpc")
    parser.add_argument("--normal", type=float, nargs=3, default=(0, 0, 1))
    parser.add_argument("--north", type=float, nargs=3)
    parser.add_argument("--width", type=float, default=22, help="Physical kpc")
    parser.add_argument("--resolution", type=int, default=401)
    parser.add_argument("--output", type=Path, default=Path("xray.png"))
    args = vars(parser.parse_args())
    out = args.pop("output")
    draw(project(table_path=args.pop("table"), **args), out)
