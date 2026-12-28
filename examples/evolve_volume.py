"""Render chronological non-cosmological AREPO snapshots with a fixed camera.

Run from the repository root. Pass one or more single-file snapshots of the
same isolated disk, in strictly increasing time order. The default writes
one image per snapshot. Optionally encode time-stamped linear dissolves.
"""

from argparse import ArgumentParser
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import pynbody
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont
from pynbody.array import SimArray

from pynbodyext.imaging.volume import (
    Camera,
    EvolutionFrame,
    JointScene,
    StellarLayer,
    TransferFunction,
    VolumeSequence,
    VoronoiVolume,
)

if __package__:
    from .animate_volume import write_movie
else:
    from animate_volume import write_movie


def isolated_clock(path: Path) -> tuple[dict, float]:
    """Read the isolated disk's clock without materializing particle fields."""
    with h5py.File(path, "r") as data:
        if "Parameters" not in data or data["Parameters"].attrs.get("ComovingIntegrationOn") != 0:
            raise ValueError(
                "This example needs a confirmed non-comoving run. Supply cosmic ages for cosmological data."
            )
        header = dict(data["Header"].attrs)
        length = float(header["UnitLength_in_cm"])
        speed = float(header["UnitVelocity_in_cm_per_s"])
        time = float(header["Time"])
    if not np.isfinite([time, length, speed]).all() or min(length, speed) <= 0:
        raise ValueError("Expected finite code time and positive physical units.")
    return header, length / speed


def elapsed_time(path: Path) -> SimArray:
    """Convert a non-comoving AREPO code time to physical elapsed Myr."""
    header, seconds = isolated_clock(path)
    return SimArray(header["Time"] * seconds, "s").in_units("Myr")


def load_scene(path: Path, *, gradients: bool = True) -> JointScene:
    """Keep every gas generator and weight star particles by their current mass."""
    sim = pynbody.load(str(path))
    sim.physical_units()
    gas = VoronoiVolume.from_gas(sim.gas, "rho")
    if gradients:
        gas = gas.with_gradients("rho", neighbors=12)
    stars = StellarLayer.from_stars(sim.s, reference="1e4 Msol", color="#ffca80", strength=2.4)
    return JointScene(gas, stars)


def transfer_function() -> TransferFunction:
    """Fixed visual density windows in physical units throughout the sequence."""
    transfer = TransferFunction()
    for peak, color in ((5e5, "#1374ce"), (3e7, "#5089ac"), (1e9, "#e0a074")):
        transfer = transfer.gaussian(
            "rho",
            center=f"{peak} Msol kpc^-3",
            sigma=0.84,
            log=True,
            color=color,
            weight_field="rho",
            reference="1e7 Msol kpc^-3",
        )
    return transfer.opacity("rho", reference="1e7 Msol kpc^-3", strength=0.12)


def fixed_camera(path: Path, width: int) -> Camera:
    """Keep the initial stellar median fixed across the run, falling back to the gas potential minimum."""
    first = pynbody.load(str(path))
    first.physical_units()
    if len(first.s):
        center = np.median(np.asarray(first.s["pos"].in_units("kpc")), axis=0)
    else:
        center = np.asarray(first.gas["pos"].in_units("kpc"))[np.argmin(first.gas["phi"])]
    return Camera(center, [0, -0.72, 0.694], (26, 16.25), 18, (width, width * 5 // 8))


def labeled_frames(frames: Iterator[EvolutionFrame], paths: list[Path], output: Path) -> Iterator[np.ndarray]:
    """Label snapshot provenance and save only actual snapshot views as stills."""
    font_path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    font = ImageFont.truetype(str(font_path), 13)
    small = ImageFont.truetype(str(font_path), 11)
    for frame in frames:
        a, b = frame.source_indices
        time = float(frame.time.in_units("Myr"))
        pixels = np.rint(frame.to_rgb(white=13, softening=0.8)[::-1] * 255).astype(np.uint8)
        ny, nx = pixels.shape[:2]
        image = Image.new("RGB", (nx, ny + 54), "#0a111b")
        image.paste(Image.fromarray(pixels), (0, 28))
        draw = ImageDraw.Draw(image)
        left, right = (paths[i].stem.rsplit("_", 1)[-1] for i in (a, b))
        label = paths[a].stem if frame.is_snapshot else f"Blend   {left} to {right}   /   {frame.fraction:.0%}"
        draw.text((10, 6), label, font=font, fill="#e0eaf6")
        draw.text((nx - 10, 6), f"{time:.2f} Myr", font=font, anchor="ra", fill="#fff3d8")
        draw.text((10, ny + 34), "Gas density", font=small, fill="#77c4fa")
        draw.text((94, ny + 34), "Stellar mass", font=small, fill="#ffca80")
        draw.text((nx - 10, ny + 34), "26 x 16.25 kpc", font=small, anchor="ra", fill="#b7c4d5")
        if frame.is_snapshot:
            if not np.isfinite(frame.rgb).all() or np.any(frame.coverage < 1 - 1e-10):
                raise ValueError("Expected finite signal and full gas coverage.")
            image.save(output / f"epoch-{a:03d}.png")
            print(f"{paths[a].name} at {time:.6f} Myr. Linear RGB sum {frame.rgb.sum():.6g}", flush=True)
        yield np.asarray(image)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("stellar-evolution"))
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--constant", action="store_true", help="Use constant cell values without gradients.")
    parser.add_argument("--dissolve-frames", type=int, help="Also encode this many uniformly timed frames to MP4.")
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if args.width < 320 or args.width % 16 or args.fps <= 0:
        parser.error("Use a width divisible by 16 and at least 320, and positive fps.")
    if args.output.exists():
        parser.error("Use a new output directory.")
    paths = args.snapshots
    if args.dissolve_frames is not None and (args.dissolve_frames < 2 or len(paths) < 2):
        parser.error("A movie needs at least two snapshots and two output frames.")
    sequence = VolumeSequence((elapsed_time(p), partial(load_scene, p, gradients=not args.constant)) for p in paths)
    camera = fixed_camera(paths[0], args.width)
    args.output.mkdir(parents=True)
    frames = sequence.render(camera, transfer_function(), batch_size=512, dissolve_frames=args.dissolve_frames)
    images = labeled_frames(frames, paths, args.output)
    if args.dissolve_frames is not None:
        width, height = camera.resolution
        write_movie(args.output / "evolution.mp4", images, (width, height + 54), args.fps)
    else:
        for _ in images:
            pass


if __name__ == "__main__":
    main()
