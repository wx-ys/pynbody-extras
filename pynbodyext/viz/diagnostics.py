"""Inspect cells, scalar samples and actual line-of-sight segments in a measured scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.colors import to_rgb
from pynbody.array import SimArray

from pynbodyext.calculate import VolumeData
from pynbodyext.plot.image import ImageData
from pynbodyext.plot.volume import Camera, JointScene, MeshFields, MeshIndex, MeshInterpolator, VoronoiVolume
from pynbodyext.plot.volume.transfer import _volume_kernel
from pynbodyext.properties import leaf_grid
from pynbodyext.util.arrays import scalar_in_units
from pynbodyext.util.rays import _bin_axis, _chords, _prepare

from .leaves import LeafVolume
from .scenes import scene


@dataclass(frozen=True, eq=False)
class RayProfile:
    """Midpoint samples and original cell values, ordered from near to far."""

    cell_ids: np.ndarray
    entry: SimArray
    exit: SimArray
    depth: SimArray
    length: SimArray
    samples: dict[str, SimArray]
    cell_values: dict[str, SimArray]


@dataclass(frozen=True, eq=False)
class MeshSlice:
    """Sampled scalar map, flattened cell IDs (-1 outside) and two-sided outlines."""

    image: ImageData
    cell_ids: np.ndarray
    boundaries: np.ndarray

    def overlay(self, rgb: Any, *, color: Any = "white", alpha: float = 1.0) -> np.ndarray:
        """Draw boundaries on a new display RGB array with matching pixel geometry."""
        data = np.asarray(rgb)
        if data.shape != (*self.cell_ids.shape, 3) or data.dtype.kind not in "iuf" or not 0 <= alpha <= 1:
            raise ValueError("Supply a matching (ny, nx, 3) RGB array and an opacity between zero and one.")
        out = data.astype(float, copy=True)
        out[self.boundaries] = (1 - alpha) * out[self.boundaries] + alpha * np.asarray(to_rgb(color))
        return out


def _gas(value: Any) -> VolumeData | VoronoiVolume:
    volume = scene(value)._backend
    if isinstance(volume, JointScene):
        volume = volume.gas
    if not isinstance(volume, (VolumeData, VoronoiVolume)):
        raise TypeError("Inspect a measured Cartesian or Voronoi volume.")
    return volume


def _fields(source: VolumeData | VoronoiVolume) -> tuple[str, ...]:
    if isinstance(source, VoronoiVolume):
        return tuple(source._fields)
    return tuple(k for k in source if k not in ("axes", "edges", "periodic", "include_rightmost"))


def ray_profile(
    source: Any, camera: Camera, *, pixel: tuple[int, int], fields: tuple[str, ...] | list[str] | None = None
) -> RayProfile:
    """Inspect one (x, y) pixel. Depth is distance from the requested near ray endpoint in kpc."""
    backend = scene(source)._backend
    volume = backend if isinstance(backend, LeafVolume) else _gas(backend)
    if len(pixel) != 2 or any(
        type(i) is bool or not isinstance(i, (int, np.integer)) or not 0 <= i < n
        for i, n in zip(pixel, camera.resolution, strict=True)
    ):
        raise ValueError("Choose a valid integer (x, y) detector pixel.")
    x, y = pixel
    if camera.projection == "fisheye" and not camera.valid_pixels[x, y]:
        raise ValueError("Pixel is outside the fisheye aperture.")
    index = int(x) * camera.resolution[1] + int(y)
    start, end = camera.rays(index, index + 1)
    available = volume.names if isinstance(volume, LeafVolume) else _fields(volume)
    keys = available if fields is None else tuple(fields)
    if isinstance(fields, str) or not keys or len(set(keys)) != len(keys) or not set(keys) <= set(available):
        raise ValueError("Choose distinct scalar fields from the source.")
    samples, raw = {}, {}
    if isinstance(volume, LeafVolume):
        ray = leaf_grid._trace(volume.tree, start[0], end[0])
        ids = ray.indices[:, 0]
        entry, leave, depth, length = ray.entry, ray.exit, ray.depth, ray.length
        for key in keys:
            raw[key] = volume.column(key)[ids].copy()
            samples[key] = raw[key].copy()
    elif isinstance(volume, VoronoiVolume):
        (ids,), length, _, distance = volume._trace(start, end)
        direction = (end - start) / distance[0]
        far = np.cumsum(length)
        depth = far - length * 0.5
        entry, leave = start + (far - length)[:, None] * direction, start + far[:, None] * direction
        xyz = start + depth[:, None] * direction
        for key in keys:
            raw[key] = volume[key][ids].copy()
            samples[key] = SimArray(volume._sample(key, ids, xyz), volume[key].units)
    else:
        grid = _prepare(volume, keys[0], keys[1:])
        ray = _chords(grid, start[0], end[0])
        ix = tuple(ray.indices.T)
        ids = np.ravel_multi_index(ix, grid[keys[0]].shape)
        entry, leave, depth, length = ray.entry, ray.exit, ray.depth, ray.length
        for key in keys:
            raw[key] = grid[key][ix].copy()
            samples[key] = raw[key].copy()
    return RayProfile(
        ids,
        SimArray(entry, "kpc"),
        SimArray(leave, "kpc"),
        SimArray(depth, "kpc"),
        SimArray(length, "kpc"),
        samples,
        raw,
    )


def _edges(labels: np.ndarray, wrap: bool) -> np.ndarray:
    kernel = _volume_kernel("viz_edges")
    if kernel is not None:
        return kernel(labels, wrap)
    mask = np.zeros_like(labels, dtype=bool)
    for axis in (0, 1):
        other = np.roll(labels, 1, axis)
        different = (labels >= 0) & (other >= 0) & (labels != other)
        if axis == 0:
            different[0] = False
        elif not wrap:
            different[:, 0] = False
        mask |= different | np.roll(different, -1, axis)
    return mask


def _idw(mesh: VoronoiVolume, points: np.ndarray, field: str, n: int, power: float) -> np.ndarray:
    k = min(n, len(mesh._index.sites))
    distance, ids = mesh._index.tree.query(points, k=k)
    distance = np.ascontiguousarray(distance.reshape(-1, k), dtype=float)
    ids = np.ascontiguousarray(ids.reshape(-1, k), dtype=np.intp)
    values = np.ascontiguousarray(mesh[field], dtype=float)
    kernel = _volume_kernel("viz_idw")
    if kernel is not None:
        return kernel(distance, ids, values, power)
    if not np.isfinite(distance).all():
        raise ValueError("Unresolved neighbour distances.")
    samples = values[ids]
    finite = np.isfinite(samples)
    nearest = np.where(finite, distance, np.inf).min(axis=1, keepdims=True)
    w = np.zeros_like(distance)
    np.divide(nearest, distance, out=w, where=finite & (distance > 0))
    w **= power
    total = w.sum(axis=1)
    clean = np.where(finite, samples, 0.0)
    scale = np.max(np.abs(clean), axis=1)
    np.divide(clean, scale[:, None], out=clean, where=scale[:, None] > 0)
    numerator = np.sum(w * clean, axis=1)
    out = np.full_like(total, np.nan)
    np.divide(numerator, total, out=out, where=total > 0)
    out = np.clip(out, -1, 1) * scale
    exact = distance[:, 0] == 0
    out[exact] = np.where(finite[exact, 0], samples[exact, 0], np.nan)
    return out


def _slice_source(
    source: Any, method: str, field: str | None, mass: str | None, bounds: Any
) -> tuple[VolumeData | VoronoiVolume, MeshInterpolator | None]:
    model = None
    volume: VolumeData | VoronoiVolume
    if isinstance(source, MeshIndex):
        if method != "reconstructed" or bounds is not None:
            raise ValueError("The prepared mesh already specifies its method and bounds.")
        source = MeshInterpolator(source, field=field, mass=mass)
        field = mass = None
    elif isinstance(source, MeshFields):
        if field is None:
            raise ValueError("Select a named field or use mesh_slices for all fields.")
        source = source[field]
        field = None
    if isinstance(source, MeshInterpolator):
        if method != "reconstructed" or any(x is not None for x in (field, mass, bounds)):
            raise ValueError("A prepared sampler already specifies the method, input and bounds.")
        model = source
        volume = source._volume
    else:
        volume = _gas(source)
        if method in ("natural_neighbor", "dtfe"):
            if not isinstance(volume, VoronoiVolume):
                raise TypeError("Mesh interpolation requires a Voronoi volume.")
            model = MeshInterpolator(volume, method=method, field=field, mass=mass, bounds=bounds)
        elif mass is not None or bounds is not None:
            raise ValueError("Mass and bounds require natural_neighbor or dtfe.")
    return volume, model


def mesh_slice(
    source: Any,
    camera: Camera,
    *,
    field: str | None = None,
    depth: Any = None,
    method: str = "reconstructed",
    mass: str | None = None,
    bounds: Any = None,
    neighbors: int = 8,
    power: float = 2.0,
    batch_size: int = 16384,
) -> MeshSlice:
    """Sample a detector at fixed distance from its near surface (default halfway).

    Use cell for original values, reconstructed for configured gradients, or
    idw for inverse-distance weighting. For natural_neighbor and dtfe, pass
    a measured source and interpolation settings or a prepared MeshInterpolator.
    These are point samples. For a conservative density grid use viz.resample.
    """
    volume, model = _slice_source(source, method, field, mass, bounds)
    field = model.field if model is not None else ("values" if field is None else field)
    d = camera.depth / 2 if depth is None else scalar_in_units(depth, "kpc", "depth")
    if not 0 <= d <= camera.depth or method not in ("cell", "reconstructed", "idw", "natural_neighbor", "dtfe"):
        raise ValueError("Select a depth on the ray and a supported mesh sampling method.")
    if (
        any(type(i) is bool or not isinstance(i, (int, np.integer)) or i < 1 for i in (batch_size, neighbors))
        or not np.isfinite(power)
        or power <= 0
    ):
        raise ValueError("Use positive integers for batch_size and neighbors and a positive finite power.")
    if method == "idw" and not isinstance(volume, VoronoiVolume):
        raise ValueError("Inverse distance weighting requires a Voronoi volume.")
    if field not in _fields(volume):
        raise KeyError(field)
    nx, ny = camera.resolution
    ids = np.full(nx * ny, -1, dtype=np.intp)
    output = np.full(nx * ny, np.nan)
    grid = _prepare(volume, field, ()) if isinstance(volume, VolumeData) else None
    for begin in range(0, nx * ny, batch_size):
        stop = min(begin + batch_size, nx * ny)
        start, end = camera.rays(begin, stop)
        xyz = start + (end - start) * (d / camera.depth)
        if isinstance(volume, VoronoiVolume):
            if volume._bounds is not None and (np.any(xyz < volume._bounds[0]) or np.any(xyz > volume._bounds[1])):
                raise ValueError("Detector slice crosses finite Voronoi bounds.")
            idx, _ = volume._index._nearest(xyz)
            ids[begin:stop] = idx
            if model is not None:
                output[begin:stop] = model.sample(xyz, batch_size=batch_size)
            elif method == "idw":
                output[begin:stop] = _idw(volume, xyz, field, neighbors, power)
            elif method == "cell":
                output[begin:stop] = volume[field][idx]
            else:
                output[begin:stop] = volume._sample(field, idx, xyz)
        else:
            assert grid is not None
            keep = np.ones(len(xyz), dtype=bool)
            indices = tuple(
                _bin_axis(xyz[:, "xyz".index(axis)], e, grid["periodic"], flag, keep)
                for axis, e, flag in zip(grid["axes"], grid["edges"], grid["include_rightmost"], strict=True)
            )
            inside = tuple(a[keep] for a in indices)
            ids[begin:stop][keep] = np.ravel_multi_index(inside, grid[field].shape)
            output[begin:stop][keep] = grid[field][inside]
    if camera.projection == "fisheye":
        invalid = ~camera.valid_pixels.ravel()
        ids[invalid], output[invalid] = -1, np.nan
    labels = np.ascontiguousarray(ids.reshape(nx, ny).T)
    units = model.site_values.units if model is not None else (grid if grid is not None else volume)[field].units
    return _detector(camera, field, output, units, labels, _edges(labels, camera.projection == "panorama"))


def _detector(
    camera: Camera, field: str, output: np.ndarray, units: Any, labels: np.ndarray, boundaries: np.ndarray
) -> MeshSlice:
    nx, ny = camera.resolution
    x, y = camera.edges
    image = ImageData(
        data=output.reshape(nx, ny).T,
        units=units,
        x_edges=np.asarray(x),
        y_edges=np.asarray(y),
        x_units=x.units,
        y_units=y.units,
        x_label=camera.axes[0],
        y_label=camera.axes[1],
        label=field,
    )
    return MeshSlice(image, labels, boundaries)


def mesh_slices(
    source: MeshFields, camera: Camera, *, depth: Any = None, batch_size: int = 16384
) -> dict[str, MeshSlice]:
    """Sample all prepared channels with shared camera rays, weights and cell outlines."""
    if not isinstance(source, MeshFields):
        raise TypeError("Use interpolate with fields or masses to prepare a multi-field sampler.")
    d = camera.depth / 2 if depth is None else scalar_in_units(depth, "kpc", "depth")
    if not 0 <= d <= camera.depth:
        raise ValueError("Choose a depth inside the camera.")
    if type(batch_size) is bool or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("Use a positive integer batch_size.")
    nx, ny = camera.resolution
    ids = np.empty(nx * ny, dtype=np.intp)
    outputs = {key: np.empty(nx * ny) for key in source.names}
    volume = source.geometry._volume
    for first in range(0, nx * ny, batch_size):
        stop = min(first + batch_size, nx * ny)
        start, end = camera.rays(first, stop)
        xyz = start + (end - start) * (d / camera.depth)
        if volume._bounds is not None and (np.any(xyz < volume._bounds[0]) or np.any(xyz > volume._bounds[1])):
            raise ValueError("Detector slice crosses finite Voronoi bounds.")
        ids[first:stop], _ = volume._index._nearest(xyz)
        for key, values in source.sample(xyz, batch_size=batch_size).items():
            outputs[key][first:stop] = values
    if camera.projection == "fisheye":
        invalid = ~camera.valid_pixels.ravel()
        ids[invalid] = -1
        for data in outputs.values():
            data[invalid] = np.nan
    labels = np.ascontiguousarray(ids.reshape(nx, ny).T)
    boundaries = _edges(labels, camera.projection == "panorama")
    labels.flags.writeable = boundaries.flags.writeable = False
    return {
        key: _detector(camera, key, data, source[key].site_values.units, labels, boundaries)
        for key, data in outputs.items()
    }
