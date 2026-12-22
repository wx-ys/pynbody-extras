"""Interpolate detector poses and optics at physical output times."""

from collections.abc import Iterable, Iterator
from math import atan, isfinite, tan
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.camera import Camera, _check_mask, _coordinates, _unit_vector

from ._time import _explicit, _frame_count, _gyr, _schedule


def _pose(camera: Camera, center: np.ndarray, normal: np.ndarray, north: np.ndarray) -> Camera:
    """Keep even the original tangent-plane widths when moving a lens."""
    return Camera._from_recipe((center, normal, north, *camera._recipe[3:]))


def _positions(values: Any) -> np.ndarray:
    _check_mask(values)
    if isinstance(values, (tuple, list)) and values and np.ndim(values[0]) == 1:
        points = np.stack([_coordinates(row, "kpc") for row in values])
    else:
        points = _coordinates(values, "kpc")
    if points.shape == (3,):
        return points[None, :]
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("Supply a single xyz point or a nonempty sequence of xyz points.")
    return points


def _transport(old: np.ndarray, new: np.ndarray, north: np.ndarray) -> np.ndarray:
    """Carry the vertical by the minimal rotation, including through a pole."""
    axis = np.cross(old, new)
    sine = np.linalg.norm(axis)
    if sine < 1e-14:
        # At a 180 degree reversal, choose the vertical itself as the rotation axis.
        return north
    return Rotation.from_rotvec(axis * (np.arctan2(sine, old @ new) / sine)).apply(north)


def _look_at(template: Camera, observers: Any, targets: Any) -> Iterator[Camera]:
    if not isinstance(template, Camera):
        raise TypeError("Supply a Camera as the initial view.")
    centers, points = np.broadcast_arrays(_positions(observers), _positions(targets))
    previous = template
    for center, point in zip(centers, points, strict=True):
        normal = _unit_vector(point - center)
        north = _transport(previous.normal, normal, previous.vertical)
        previous = _pose(template, center, normal, north)
        yield previous


def _aim_vectors(cameras: list[Camera], targets: Any) -> np.ndarray:
    points = np.broadcast_to(_positions(targets), (len(cameras), 3))
    offsets = points - np.array([camera.center for camera in cameras])
    for i, camera in enumerate(cameras):
        if not np.allclose(_unit_vector(offsets[i]), camera.normal, rtol=0, atol=1e-12):
            raise ValueError("Each key camera must already point at its target.")
        if i and np.linalg.norm(camera.normal + cameras[i - 1].normal) < 1e-14:
            raise ValueError("The target crosses the observer. Add an intermediate key away from the crossing.")
    return offsets


def _span(a: float, b: float, weight: float) -> float:
    """Interpolate nonnegative lens parameters without drifting beyond a limit."""
    return a + weight * (b - a) if weight < 0.5 else b + (1 - weight) * (a - b)


def _interpolate(a: Camera, b: Camera, weight: float, basis: np.ndarray, aim: np.ndarray | None) -> Camera:
    normal, north = basis[:, 2], basis[:, 1]
    if aim is not None:
        direction = _unit_vector(aim)
        north = _transport(normal, direction, north)
        normal = direction
    elif a._recipe[1:3] == b._recipe[1:3]:
        # Preserve the exact rays when a tracked object only translates.
        normal, north = a._recipe[1:3]
    center = np.where(a.center == b.center, a.center, (1 - weight) * a.center + weight * b.center)
    depth = _span(a.depth, b.depth, weight)
    near = None if a.projection == "orthographic" else _span(a.near, b.near, weight)
    lens = a._recipe[7:]
    if a.projection == "fisheye":
        lens = (a.projection, _span(a.fov, b.fov, weight))
    # Interpolate perspective angles, retaining exact tangent-plane spans
    # when a field angle is fixed.
    width = tuple(
        2 * tan(_span(atan(x / 2), atan(y / 2), weight))
        if a.projection == "perspective" and x != y
        else _span(x, y, weight)
        for x, y in zip(a._recipe[3], b._recipe[3], strict=True)
    )
    return Camera._from_recipe((center, normal, north, width, a.resolution, depth, near, *lens))


def _keyframes(
    keys: Iterable[tuple[Any, Camera]], times: Iterable[Any] | None, frames: int | None, easing: str, targets: Any
) -> list[Camera]:
    cameras: list[Camera] = []
    epochs: list[float] = []
    for time, camera in keys:
        if not isinstance(camera, Camera):
            raise TypeError("Supply a Camera at every key.")
        t = scalar_in_units(_gyr(time), "Gyr", "time")
        if not isfinite(t) or (epochs and t <= epochs[-1]):
            raise ValueError("Key times must be finite and strictly increasing.")
        if cameras and (camera.projection != cameras[0].projection or camera.resolution != cameras[0].resolution):
            raise ValueError("All keys must have the same projection and resolution.")
        epochs.append(t)
        cameras.append(camera)
    if not cameras:
        raise ValueError("Supply at least one camera key.")
    if easing not in ("linear", "smooth", "quadratic_inout"):
        raise ValueError("Choose linear, smooth or quadratic_inout easing.")
    frames = _frame_count(frames, times, len(epochs), "frames")
    aims = None if targets is None else _aim_vectors(cameras, targets)
    ticks = _schedule(tuple(epochs), frames) if times is None else _explicit(tuple(epochs), times)
    output: list[Camera] = []
    between: list[tuple[int, int, int, float]] = []
    for _, left, right, fraction in ticks:
        if left != right:
            between.append((len(output), left, right, fraction))
        output.append(cameras[left])
    if not between:
        return output

    # The principal rotation vector of the relative quaternion gives shortest-arc
    # SLERP. Acting on the entire detector basis retains roll at the poles.
    rotations = Rotation.from_matrix(
        np.array([[c.horizontal, c.vertical, c.normal] for c in cameras]).transpose(0, 2, 1)
    )
    slots, starts, ends, fractions = zip(*between, strict=True)
    weights = np.asarray(fractions)
    if easing == "smooth":
        weights = weights**2 * (3 - 2 * weights)
    elif easing == "quadratic_inout":
        weights = np.where(weights < 0.5, 2 * weights**2, 1 - 2 * (1 - weights) ** 2)
    initial = rotations[np.asarray(starts)]
    delta = rotations[np.asarray(ends)] * initial.inv()
    bases = (Rotation.from_rotvec(weights[:, None] * delta.as_rotvec()) * initial).as_matrix()
    for index, left, right, weight, basis in zip(slots, starts, ends, weights, bases, strict=True):
        aim = None if aims is None else (1 - weight) * aims[left] + weight * aims[right]
        output[index] = _interpolate(cameras[left], cameras[right], float(weight), basis, aim)
    return output
