"""Compare intrinsic and extincted i,r,g stellar light on a periodic AREPO mesh.

Run from the repository root with the AGORA test snapshot, or pass a
single-file non-comoving disk snapshot with EMP or GFM stellar fields.
"""

from argparse import ArgumentParser
from pathlib import Path

import h5py
import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from pynbody.array import SimArray
from scipy.ndimage import gaussian_filter

from pynbodyext.imaging.volume import JointScene, RenderResult, StellarLayer, TransferFunction, VoronoiVolume

if __package__:
    from .evolve_volume import elapsed_time, fixed_camera
else:
    from evolve_volume import elapsed_time, fixed_camera

# Direct-beam C_ext/H divided by dust mass/H for Draine's MW R_V=3.1 model.
# Interpolated at pynbody's approximate i,r,g central wavelengths. These are
# monochromatic estimates. See docs/conservative_starlight.md for the source.
KAPPA = SimArray([20143.1, 27060.5, 40271.7], "cm^2 g^-1")
REFERENCE = "1e24 erg s^-1 Hz^-1"


def load_population_scene(path: Path) -> tuple[JointScene, np.ndarray]:
    """Keep every generator. Verify identity before reading code-unit birth properties."""
    now = float(elapsed_time(path).in_units("s"))
    sim = pynbody.load(str(path))
    sim.physical_units()
    with h5py.File(path, "r") as file:
        h = file["Header"].attrs
        if h.get("NumFilesPerSnapshot", 1) != 1 or h.get("HubbleParam", 1) != 1:
            raise ValueError("The example expects one complete isolated snapshot with h=1.")
        if not len(sim.s):
            raise ValueError("The stellar comparison requires at least one stellar population.")
        for group, particles in (("PartType0", sim.gas), ("PartType4", sim.s)):
            if not np.array_equal(particles["iord"], file[group]["ParticleIDs"][:]):
                raise ValueError("Particle order does not match the input file.")
        star = file["PartType4"]
        emp = "EMP_StellarFormationTime" in star
        formation = star["EMP_StellarFormationTime" if emp else "GFM_StellarFormationTime"][:].astype(float)
        initial = star["EMP_InitialStellarMass" if emp else "GFM_InitialMass"][:].astype(float)
        t_unit = h["UnitLength_in_cm"] / h["UnitVelocity_in_cm_per_s"]
        if np.any(formation < 0):
            raise ValueError("Negative formation times require an explicit wind-particle selection.")
        # Subtract in code units to preserve zero ages at the last step.
        if not np.isclose(now, h["Time"] * t_unit):
            raise ValueError("Inconsistent time conversion.")
        age = SimArray((h["Time"] - formation) * t_unit, "s")
        birth_mass = SimArray(initial * h["UnitMass_in_g"], "g")
        name = "Metallicity" if emp else "GFM_Metallicity"
        stars = StellarLayer.from_population(
            sim.s, age=age, initial_mass=birth_mass, metallicity=star[name][:], reference=REFERENCE
        )
        metals = file["PartType0"][name][:]
    mass = sim.gas["mass"].in_units("Msol")
    cells = VoronoiVolume(sim.gas["pos"], boxsize=sim.properties["boxsize"], rho=sim.gas["rho"], metals=metals)
    gas = cells.with_gradients("rho", conservative=True, cell_integrals={"rho": mass}, neighbors=12)
    return JointScene(gas, stars), np.asarray(mass, dtype=float)


def render_pair(
    path: Path, scene: JointScene, width: int, dust_to_metals: float = 0.3
) -> tuple[RenderResult, RenderResult]:
    """Render intrinsic and extincted stellar light at the same exposure."""
    camera = fixed_camera(path, width)
    clear = TransferFunction()
    dust = clear.dust("rho", metallicity_field="metals", dust_to_metals=dust_to_metals, kappa=KAPPA)
    return scene.render(camera, clear, batch_size=512), scene.render(camera, dust, batch_size=512)


def save_comparison(path: Path, clear: RenderResult, dusty: RenderResult, fraction: float, output: Path) -> None:
    """Display a matched Gaussian PSF after transport. Leave the raw frames unchanged."""
    width, height = clear.camera.resolution
    scale = width / 416
    sigma = (1.1 * scale, 1.1 * scale, 0)
    before, after = [gaussian_filter(frame.rgb, sigma, mode="constant") for frame in (clear, dusty)]
    white = float(np.quantile(before.max(axis=-1), 0.998))
    if white <= 0:
        white = float(before.max())
    if white <= 0:
        raise ValueError("No stellar light in this view.")
    visible = before[..., 2] > 0.0005 * white
    ratio = np.divide(after[..., 2], before[..., 2], where=visible, out=np.ones_like(visible, dtype=float))
    attenuation = np.ma.array(-2.5 * np.log10(np.maximum(ratio, 1e-30)), mask=~visible)
    transmission = dusty.rgb.sum(axis=(0, 1)) / clear.rgb.sum(axis=(0, 1))
    x, y = clear.camera.edges
    extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))

    bg, label, note = "#0b1019", "#f1f5fc", "#afbed1"
    fig = Figure(figsize=(15.5, 5.75), facecolor=bg)
    FigureCanvasAgg(fig)
    fig.text(0.035, 0.876, "Starlight through foreground dust", fontsize=21, color=label, weight="bold")
    epoch = float(elapsed_time(path).in_units("Myr"))
    fig.text(0.965, 0.888, f"{path.stem}    /    {epoch:.2f} Myr", color=label, ha="right", fontsize=13)
    fig.text(
        0.035,
        0.808,
        "LSST  i · r · g     /     Same camera, stretch and point spread function",
        fontsize=11,
        color=note,
    )
    fig.text(
        0.965, 0.808, f"Dust / metals   {fraction:.2f}     ·     MW   Rᵥ = 3.1", ha="right", color=note, fontsize=11
    )
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.035, right=0.965, top=0.7, bottom=0.18, wspace=0.045)
    for ax, title in zip(
        axes, ["Intrinsic stellar populations", "Direct light after extinction", "Effective g attenuation"], strict=True
    ):
        ax.set_axis_off()
        ax.set_title(title, loc="left", pad=9, fontsize=12, color=label)
        ax.set_facecolor("black")
    for ax, image in zip(axes[:2], (before, after), strict=True):
        view = RenderResult(clear.camera, image, clear.transmittance, clear.coverage)
        view.draw(ax=ax, white=white, softening=white * 0.012, interpolation="bilinear")
        ax.plot([-11.8, -6.8], [-7, -7], color=label, lw=1.8)
        ax.text(-11.8, -6.3, "5 kpc", fontsize=9, color=label)
    cmap = LinearSegmentedColormap.from_list("dust", ["#181733", "#573572", "#b24973", "#fb8f52", "#fff1af"])
    cmap.set_bad("black")
    image = axes[2].imshow(
        attenuation, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=3, interpolation="nearest"
    )
    bar = fig.colorbar(
        image, cax=fig.add_axes([0.665, 0.112, 0.259, 0.018]), orientation="horizontal", ticks=[0, 1, 2, 3]
    )
    bar.ax.tick_params(colors=note, labelsize=9, length=2)
    bar.outline.set_visible(False)
    fig.text(0.963, 0.111, "mag", ha="right", color=note, fontsize=10)
    fig.text(0.035, 0.106, "Fraction of intrinsic light received", fontsize=11, color=note)
    for i, (band, value, color) in enumerate(zip("irg", transmission, ["#ffaf90", "#abdfac", "#9acaff"], strict=True)):
        fig.text(0.356 + i * 0.092, 0.105, f"{band}   {value:.1%}", fontsize=13, color=color, weight="bold")
    fig.savefig(output, dpi=135)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, nargs="?", default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("stellar-dust"))
    parser.add_argument("--width", type=int, default=416)
    parser.add_argument("--dust-to-metals", type=float, default=0.3)
    args = parser.parse_args()
    if args.output.exists() or args.width < 32 or args.width % 8 or not 0 <= args.dust_to_metals <= 1:
        parser.error("Use a new directory, width divisible by 8 and at least 32, and dust-to-metals in [0, 1].")
    scene, mass = load_population_scene(args.snapshot)
    gas = scene.gas
    cells = gas.cell_geometry()
    vol = np.asarray(cells.volumes)
    mean_mass = np.asarray(gas["rho"].in_units("Msol kpc^-3")) * vol
    np.testing.assert_allclose(mean_mass, mass, rtol=1e-12, atol=0)
    print(f"{len(mass):,} cells, {len(scene.stars.positions):,} stars. Gas mass {mass.sum():.10g} Msol.", flush=True)
    print(
        f"Relative L1 residual of normalized cell means {np.abs(mean_mass - mass).sum() / mass.sum():.3g}", flush=True
    )
    clear, dusty = render_pair(args.snapshot, scene, args.width, args.dust_to_metals)
    for frame in (clear, dusty):
        if not np.isfinite(frame.rgb).all():
            raise ValueError("Invalid stellar light.")
    args.output.mkdir(parents=True)
    save_comparison(args.snapshot, clear, dusty, args.dust_to_metals, args.output / "comparison.png")
    np.savez_compressed(
        args.output / "starlight.npz",
        intrinsic=clear.rgb * 1e24,
        extincted=dusty.rgb * 1e24,
        units="erg s^-1 Hz^-1",
        bands=["i", "r", "g"],
        kappa_cm2_g=np.asarray(KAPPA),
        dust_to_metals=args.dust_to_metals,
        epoch_myr=float(elapsed_time(args.snapshot).in_units("Myr")),
    )
    print("Direct / intrinsic (i,r,g)", dusty.rgb.sum(axis=(0, 1)) / clear.rgb.sum(axis=(0, 1)))


if __name__ == "__main__":
    main()
