"""Move cameras and select physical targets on the original detector."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.volume import Camera, JointScene, VoronoiVolume
from pynbodyext.imaging.volume._reduce import _relative_paths
from pynbodyext.imaging.volume.animation import _rotate
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import _coordinates
from pynbodyext.viz.diagnostics import ray_profile

if TYPE_CHECKING:
    from pynbodyext.viz.scenes import Scene


def changed(camera: Camera, **updates: Any) -> Camera:
    return Camera.from_dict({**camera.to_dict(), **updates})


def rotate(camera: Camera, yaw: float, pitch: float) -> Camera:
    """Apply yaw then pitch in degrees about the moving vertical and horizontal."""
    first = _rotate(camera, camera.vertical, camera.center, scalar_in_units(yaw, "deg", "yaw"))
    return _rotate(first, first.horizontal, first.center, scalar_in_units(pitch, "deg", "pitch"))


def zoom(camera: Camera, factor: float) -> Camera:
    ratio = scalar_in_units(factor, "1", "zoom")
    if ratio <= 0:
        raise ValueError("Choose a positive zoom factor.")
    if camera.projection == "panorama":
        raise ValueError("A panorama covers the full sky.")
    if camera.projection == "fisheye":
        return changed(camera, fov=min(camera.fov / ratio, 360.0))
    return changed(camera, width=[w / ratio for w in camera.to_dict()["width"]])


def pan(camera: Camera, dx: Any, dy: Any) -> Camera:
    delta = camera.horizontal * scalar_in_units(dx, "kpc", "dx") + camera.vertical * scalar_in_units(dy, "kpc", "dy")
    return changed(camera, center=(camera.center + delta).tolist())


def position(camera: Camera, center: Any) -> Camera:
    return changed(camera, center=_coordinates(center, "kpc").tolist())


def target(
    source: Scene, camera: Camera, pixel: tuple[int, int], *, field: str, method: str, threshold: Any, depth: Any
) -> np.ndarray | None:
    """Evaluate only the requested full-resolution ray. Resolve ties from near to far."""
    if method not in ("peak_density", "weighted_depth", "first_surface"):
        raise ValueError("Choose peak_density, weighted_depth or first_surface.")
    if (method == "first_surface") != (threshold is not None) or (depth is not None and method != "peak_density"):
        raise ValueError("Supply a threshold only for first_surface or select a depth directly.")
    if depth is not None:
        from pynbodyext.util._integers import is_integer

        if len(pixel) != 2 or any(
            not is_integer(i, 0) or i >= n for i, n in zip(pixel, camera.resolution, strict=True)
        ):
            raise ValueError("Choose a valid detector pixel.")
        if camera.projection == "fisheye" and not camera.valid_pixels[pixel]:
            raise ValueError("Pixel is outside the fisheye aperture.")
        distance = scalar_in_units(depth, "kpc", "depth")
        if not 0 <= distance <= camera.depth:
            raise ValueError("Depth must lie within this detector.")
    else:
        gas = source._backend.gas if isinstance(source._backend, JointScene) else source._backend
        if isinstance(gas, VoronoiVolume) and field in gas._gradients:
            raise ValueError("Inspect the reconstructed ray and select depth explicitly.")
        ray = ray_profile(source, camera, pixel=pixel, fields=(field,))
        values = ray.samples[field]
        v = np.asarray(values, dtype=float)
        good = np.isfinite(v)
        if method == "first_surface":
            limit = scalar_in_units(threshold, values.units, "threshold")
            hits = np.flatnonzero(good & (v >= limit))
            return np.asarray(ray.entry[hits[0]]).copy() if hits.size else None
        if np.any(v[good] < 0):
            raise ValueError("Use a nonnegative field for density focusing.")
        good &= v > 0
        if not good.any():
            return None
        if method == "peak_density":
            distance = float(ray.depth[np.argmax(np.where(good, v, -np.inf))])
        else:
            lengths = np.asarray(ray.length[good])
            density = v[good]
            w, _ = _relative_paths(lengths, density, density, np.array([0, len(lengths)]))
            w = w / w.max()
            distance = float(np.dot(np.asarray(ray.depth[good]), w / w.sum()))
    index = int(pixel[0]) * camera.resolution[1] + int(pixel[1])
    start, end = camera.rays(index, index + 1)
    return start[0] + (end[0] - start[0]) * (distance / camera.depth)


def linked(camera: Camera, previous: Camera, sync: tuple[str, ...]) -> Camera:
    """Copy selected pose parameters while preserving the recipient detector."""
    data = camera.to_dict()
    updates = {}
    if "center" in sync:
        updates["center"] = data["center"]
    if "orientation" in sync:
        updates.update(normal=data["normal"], north=data["north"])
    if "width" in sync:
        if camera.projection != previous.projection:
            raise ValueError("Synchronizing width requires matching projection types.")
        if camera.projection == "fisheye":
            updates["fov"] = data["fov"]
        else:
            updates["width"] = data["width"]
    return changed(previous, **updates)
