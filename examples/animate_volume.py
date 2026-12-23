"""Orbit the AGORA disk using the original gas sites and a fixed density transfer.

From the repository root run
uv run --no-sync python examples/animate_volume.py --output agora-orbit.mp4
FFmpeg is only required for the command-line encoder.
"""

import shutil
import subprocess
from argparse import ArgumentParser
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pynbody

from pynbodyext.imaging.volume import Camera, CameraPath, RenderResult, TransferFunction, VoronoiVolume


def build_orbit(snapshot: Path, *, width: int, frames: int) -> tuple[VoronoiVolume, CameraPath, TransferFunction]:
    """Use every gas generator. Only the camera moves during this orbit."""
    sim = pynbody.load(str(snapshot))
    sim.physical_units()
    gas = sim.gas
    positions = np.asarray(gas["pos"].in_units("kpc"), dtype=float)
    center = positions[np.argmin(gas["phi"])]
    scene = VoronoiVolume(positions - center, rho=gas["rho"].in_units("Msol kpc^-3"))
    camera = Camera([0, 0, 0], [0, -0.8, 0.6], (44, 24.75), 36, (width, width * 9 // 16))
    path = CameraPath.orbit(camera, frames, axis=[1, 0, 0])
    transfer = TransferFunction()
    for peak, color in ((1e5, "#378eff"), (5e6, "#fe974d"), (2e8, "#fff2dc")):
        transfer = transfer.gaussian(
            "rho",
            center=f"{peak} Msol kpc^-3",
            sigma=0.76,
            log=True,
            color=color,
            weight_field="rho",
            reference="1e7 Msol kpc^-3",
        )
    return scene, path, transfer.opacity("rho", reference="1e7 Msol kpc^-3", strength=0.25)


def _display(frame: RenderResult) -> np.ndarray:
    """Use a single exposure and convert the bottom-up image to top-down RGB bytes."""
    rgb = frame.to_rgb(white=4.0, softening=0.09)
    return np.ascontiguousarray(np.rint(255 * rgb[::-1]), dtype=np.uint8)


def movie_frames(
    scene: VoronoiVolume, path: CameraPath, transfer: TransferFunction, *, workers: int = 1
) -> Iterator[np.ndarray]:
    """Bound outstanding frames while preserving the order of the camera path."""
    if workers <= 0:
        raise ValueError("workers must be positive.")
    if workers == 1:
        for frame in path.render(scene, transfer):
            yield _display(frame)
        return

    def draw(camera: Camera) -> np.ndarray:
        return _display(scene.render(camera, transfer, batch_size=2048))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque(pool.submit(draw, camera) for camera in path[:workers])
        for camera in path[workers:]:
            yield pending.popleft().result()
            pending.append(pool.submit(draw, camera))
        for future in pending:
            yield future.result()


def write_movie(output: Path, frames: Iterator[np.ndarray], resolution: tuple[int, int], fps: int) -> None:
    """Pipe RGB images to FFmpeg and publish the movie only after a successful encode."""
    from tempfile import TemporaryDirectory

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required for MP4 output. Use movie_frames for raw arrays.")
    nx, ny = resolution
    with TemporaryDirectory(dir=output.parent) as tmp:
        video = Path(tmp) / "orbit.mp4"
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{nx}x{ny}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            assert process.stdin is not None
            with process.stdin as stream:
                for i, image in enumerate(frames, start=1):
                    if image.shape != (ny, nx, 3) or image.dtype != np.uint8:
                        raise ValueError("Expected RGB bytes matching the camera resolution.")
                    stream.write(image.tobytes())
                    if i == 1 or i % fps == 0:
                        print(f"Encoded frame {i}", flush=True)
            if process.wait():
                raise RuntimeError(f"FFmpeg exited with status {process.returncode}.")
        with video.open("rb") as source, output.open("xb") as destination:
            shutil.copyfileobj(source, destination)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("testdata/arepo/agora_100.hdf5"))
    parser.add_argument("--output", type=Path, default=Path("agora-orbit.mp4"))
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=320, help="Ray columns, in multiples of 32 for 16:9 YUV420.")
    parser.add_argument("--workers", type=int, default=1, help="Number of frames to process concurrently.")
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".mp4":
        parser.error("Choose an unused .mp4 output path.")
    if args.width % 32 or min(args.frames, args.fps, args.width, args.workers) <= 0:
        parser.error("Use positive parameters and a width divisible by 32.")
    scene, path, transfer = build_orbit(args.snapshot, width=args.width, frames=args.frames)
    images = movie_frames(scene, path, transfer, workers=args.workers)
    write_movie(args.output, images, path[0].resolution, args.fps)
    print(args.output)


if __name__ == "__main__":
    main()
