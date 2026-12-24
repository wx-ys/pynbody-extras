"""Compose ordinary camera views and checkpoint rendered display frames."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from pynbodyext.imaging.volume import Camera, CameraSample
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["cubemap", "stereo", "write_frames"]


def cubemap(camera: Camera, *, resolution: int) -> dict[str, Camera]:
    """Cover a radial camera's sky with six square 90-degree perspective views.

    Parameters
    ----------
    camera : Camera
        Radial template providing the observer, orientation, near distance
        and depth in kpc. The input field angle is ignored.
    resolution : int
        Number of pixels per side of each face.

    Returns
    -------
    dict of str to Camera
        Front, right, back, left, top and bottom faces in that order.

    See Also
    --------
    Camera.panorama : Sample a single longitude-latitude image.
    stereo : Generate two laterally displaced views.

    Notes
    -----
    Side faces keep the original up direction. The top and bottom faces
    point their upper edges towards the back and front respectively. Use
    the same scene and display scaling for all six observations.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> sky = viz.Camera.panorama([0, 0, 0], [0, 0, 1], 5, (40, 20))
    >>> faces = viz.cubemap(sky, resolution=10)
    >>> assert len(faces) == 6 and faces["front"].resolution == (10, 10)
    """
    if not isinstance(camera, Camera) or camera.projection == "orthographic":
        raise ValueError("A cubemap needs a radial observer.")
    size = as_integer(resolution, "resolution")
    n = camera.normal
    h = np.cross(camera.vertical, n)
    h /= np.linalg.norm(h)
    v = np.cross(n, h)
    axes = {"front": (n, v), "right": (h, v), "back": (-n, v), "left": (-h, v), "top": (v, -n), "bottom": (-v, n)}
    return {
        name: Camera.perspective(camera.center, axis, 90, camera.depth, size, north=up, near=camera.near)
        for name, (axis, up) in axes.items()
    }


def stereo(camera: Camera, *, baseline: Any) -> tuple[Camera, Camera]:
    """Offset two parallel perspective views along the camera's horizontal axis.

    Parameters
    ----------
    camera : Camera
        Perspective camera at the midpoint between the two observers.
    baseline : quantity
        Nonnegative physical separation in kpc. Zero reproduces the input.

    Returns
    -------
    tuple of Camera
        Left and right views in detector order with unchanged optics and depth.

    See Also
    --------
    cubemap : Generate six views around one observer.

    Notes
    -----
    The optical axes stay parallel and the detectors remain symmetric.
    Zero disparity occurs at infinity. No finite convergence plane is imposed.
    Recenter the observer if coordinate rounding changes the displacement
    vector by more than one percent of the baseline.

    Examples
    --------
    >>> from pynbodyext import viz
    >>> cam = viz.Camera.perspective([0, 0, 0], [0, 0, 1], 70, 8, 20)
    >>> left, right = viz.stereo(cam, baseline="500 pc")
    >>> assert right.center[0] - left.center[0] == 0.5
    """
    if not isinstance(camera, Camera) or camera.projection != "perspective":
        raise ValueError("Stereo requires a perspective camera.")
    distance = scalar_in_units(baseline, "kpc", "baseline")
    if distance < 0:
        raise ValueError("Supply a nonnegative baseline.")
    if distance == 0:
        return camera, camera
    offset = 0.5 * distance * camera.horizontal
    # Test the whole displacement. A small component can round away with
    # negligible error, or the same rounding can rotate a diagonal baseline.
    with np.errstate(over="ignore", invalid="ignore"):
        left, right = camera.center - offset, camera.center + offset
        error = np.linalg.norm((right - left) / distance - camera.horizontal)
    if not np.isfinite(error) or error > 0.01:
        raise ValueError("Unresolved baseline. Recenter the observer.")
    settings = camera.to_dict()
    return Camera.from_dict(dict(settings, center=left.tolist())), Camera.from_dict(
        dict(settings, center=right.tolist())
    )


def _description(frame: Any) -> dict[str, Any]:
    if isinstance(frame, Camera):
        return {"camera": frame.to_dict()}
    if isinstance(frame, CameraSample):
        return {
            "camera": frame.camera.to_dict(),
            "time_gyr": scalar_in_units(frame.time, "Gyr", "time"),
            "source_indices": frame.source_indices,
            "fraction": frame.fraction,
        }
    if isinstance(frame, Mapping):
        return {"settings": dict(frame)}
    raise TypeError("Use a Camera, CameraSample or JSON mapping for each frame.")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_frames(
    path: str | Path,
    frames: Iterable[Any],
    *,
    render: Callable[[Any], Any],
    recipe: Mapping[str, Any],
    resume: bool = False,
) -> tuple[Path, ...]:
    """Checkpoint numeric display frames and resume a matching sequence by file digest.

    Parameters
    ----------
    path : str or Path
        New directory, or the same directory for a resumed sequence.
    frames : iterable
        A CameraPath, CameraTimeline or ordered JSON mappings. The schedule
        is retained in memory and written to frames.json before rendering.
    render : callable
        Receives the original per-frame item. Return a numeric array of shape
        (ny, nx), (ny, nx, 3) or (ny, nx, 4). Only one image is written at a time.
    recipe : mapping
        JSON-compatible settings including a nonempty source version string
        under "source". Include the display parameters and renderer version.
    resume : bool, default False
        Verify the schedule, recipe and per-file SHA-256 digests. Render
        missing or damaged frames again.

    Returns
    -------
    tuple of Path
        Ordered NumPy files readable with np.load(..., allow_pickle=False).

    See Also
    --------
    write_tiles : Resume a measured observation on one large detector.

    Notes
    -----
    Use one writer per directory and immutable frame descriptors. The caller
    identifies all inputs and callback settings. Source arrays and callback
    code are neither inspected nor saved. The files contain display pixels
    only. The manifest and per-frame digests are separate from scientific
    result storage.

    Examples
    --------
    >>> import numpy as np
    >>> from tempfile import TemporaryDirectory
    >>> from pathlib import Path
    >>> from pynbodyext import viz
    >>> with TemporaryDirectory() as d:
    ...     paths = viz.write_frames(
    ...         Path(d) / "film",
    ...         [{"value": 2}],
    ...         recipe={"source": "example-v1"},
    ...         render=lambda item: np.full((2, 3), item["value"]),
    ...     )
    ...     assert np.load(paths[0], allow_pickle=False).sum() == 12
    """
    if not isinstance(resume, bool) or not callable(render):
        raise TypeError("Supply a render callback and a Boolean resume flag.")
    if not isinstance(recipe, Mapping) or not isinstance(recipe.get("source"), str) or not recipe["source"].strip():
        raise ValueError("Identify the source version in the frame recipe.")
    items = tuple(frames)
    if not items:
        raise ValueError("Supply at least one frame.")
    data = {"version": 1, "recipe": dict(recipe), "frames": [_description(item) for item in items]}
    expected = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    root = Path(path)
    manifest = root / "frames.json"
    if resume:
        if not manifest.is_file() or manifest.read_bytes() != expected:
            raise ValueError("Frame inputs and recipe must match the existing sequence.")
    else:
        root.mkdir(parents=True)
    output = tuple(root / f"frame-{k:06}.npy" for k in range(len(items)))
    with TemporaryDirectory(dir=root) as directory:
        stage = Path(directory)
        if not resume:
            (stage / manifest.name).write_bytes(expected)
            (stage / manifest.name).replace(manifest)
        for frame, target in zip(items, output, strict=True):
            receipt = target.with_suffix(".sha256")
            if resume and target.is_file() and receipt.is_file() and receipt.read_bytes() == _digest(target).encode():
                continue
            pixels = render(frame)
            array = np.asarray(pixels)
            if (
                array.dtype.kind not in "iuf"
                or array.ndim not in (2, 3)
                or (array.ndim == 3 and array.shape[2] not in (3, 4))
                or not array.size
                or np.ma.is_masked(pixels)
            ):
                raise ValueError("Render one nonempty numeric scalar, RGB or RGBA image per frame.")
            temp = stage / target.name
            np.save(temp, array, allow_pickle=False)
            del pixels, array
            (stage / receipt.name).write_bytes(_digest(temp).encode())
            temp.replace(target)
            (stage / receipt.name).replace(receipt)
    return output
