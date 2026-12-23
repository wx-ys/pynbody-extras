"""Create transient particle, surface and high dynamic range previews."""

import warnings
from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import numpy as np
from pynbody import units

from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.registration import factor
from pynbodyext.imaging.volume import Camera, RenderResult
from pynbodyext.imaging.volume.multiband import _number
from pynbodyext.util.arrays import array_unit_source, lengths_in_kpc, unit_label_for_storage

from . import _gpu

__all__ = ["hdr_rgb", "particle_preview", "surface_rgb"]

_Backend = Literal["numpy", "gpu", "auto"]


def _use_gpu(backend: _Backend) -> bool:
    if backend not in ("numpy", "auto", "gpu"):
        raise ValueError("Choose backend='numpy', 'gpu' or 'auto'.")
    return backend != "numpy"


def _dispatch(backend: _Backend, operation: Callable[[], np.ndarray]) -> np.ndarray | None:
    try:
        return operation()
    except RuntimeError as exc:
        if backend != "auto":
            raise
        warnings.warn(f"Using NumPy for this preview. {exc}", RuntimeWarning, stacklevel=3)
        return None


def _pixels(delta: np.ndarray, axes: np.ndarray, size: np.ndarray, nx: int, ny: int) -> np.ndarray:
    local = delta @ axes.T
    keep = ((local >= -size / 2) & (local < size / 2)).all(axis=1)
    coords = (local[keep, :2] / size[:2] + 0.5) * (nx, ny)
    ix, iy = np.minimum(coords.astype(np.intp), (nx - 1, ny - 1)).T
    pixels = np.full(len(delta), nx * ny, dtype=np.intp)
    pixels[keep] = iy * nx + ix
    return pixels


def particle_preview(
    camera: Camera, positions: Any, mass: Any, *, smooth: Any = None, backend: _Backend = "numpy"
) -> np.ndarray:
    """Preview orthographic projected masses in Msol per square kpc, in image order.

    Parameters
    ----------
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    positions : array_like
        Finite xyz positions, shape (N, 3), in physical kpc.
    mass : array_like
        One mass per particle in Msol.
    smooth : array_like, optional
        Positive smoothing lengths in kpc. Omit for single-pixel deposition.
    backend : {'numpy', 'gpu', 'auto'}, default 'numpy'
        Use NumPy, optional WebGPU or automatic selection for display effects.

    Returns
    -------
    ndarray
        Mass surface density in Msol/kpc², shape (ny, nx), without attached
        units.

    See Also
    --------
    SpatialIndex : Select nested subsets before previewing.

    Notes
    -----
    Pass physical positions in kpc and masses in Msol or unit-bearing columns.
    By default each point deposits into one pixel with float64 accumulation.
    With positive smoothing lengths, sample the projected cubic spline at
    pixel centres. Both modes clip particle centres to the depth interval
    (near inclusive, far exclusive). SPH support can reach in from the sides.
    No wrapping or attenuation is applied. WebGPU uses float32. For analysis
    use the scientific deposition and observation APIs.

    Examples
    --------
    Use two unit-area pixels and deposit one particle in the camera volume.

    >>> from pynbodyext import viz
    >>> c = viz.Camera((0, 0, 0), (0, 0, 1), (2, 1), 2, (2, 1))
    >>> m = viz.particle_preview(c, [[0.5, 0, 0]], [3])
    >>> assert m.shape == (1, 2) and m.sum() == 3
    """
    if not isinstance(camera, Camera) or camera.projection != "orthographic":
        raise ValueError("Use an orthographic camera for a particle preview.")
    xyz = lengths_in_kpc(positions)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("Supply positions with shape (n, 3).")
    if np.ma.is_masked(mass):
        raise ValueError("Particle masses cannot be masked.")
    mass = array_unit_source(mass)
    weights = np.asarray(mass.in_units("Msol") if units.has_unit(mass) else mass)
    if (
        weights.shape != (len(xyz),)
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
    ):
        raise ValueError("Supply one finite nonnegative mass per particle.")

    gpu = _use_gpu(backend)
    if smooth is not None:
        from . import _preview_sph

        if gpu:
            result = _dispatch(backend, lambda: _preview_sph.project(camera, xyz, weights, smooth, gpu=True))
            if result is not None:
                return result
        return _preview_sph.project(camera, xyz, weights, smooth, gpu=False)

    nx, ny = camera.resolution
    size = np.array([np.ptp(edge) for edge in map(np.asarray, camera.edges)] + [camera.depth])
    area = (size[0] / nx) * (size[1] / ny)
    axes = np.stack((camera.horizontal, camera.vertical, camera.normal))
    params = np.vstack((np.column_stack((axes, size)), (nx, ny, 0, 0)))
    # Include one extra bin for clipped points. Bound scratch space independently
    # of the snapshot size and centre before narrowing coordinates to float32.
    total = np.zeros(nx * ny + 1)
    block = 1 << 20
    for first in range(0, len(xyz), block):
        part = slice(first, first + block)
        delta = xyz[part] - camera.center
        pixels = _dispatch(backend, partial(_gpu.compute, _gpu.PARTICLES, len(delta), delta, params)) if gpu else None
        if pixels is None:
            gpu = False
            pixels = _pixels(delta, axes, size, nx, ny)
        else:
            ambiguous = pixels > nx * ny
            if ambiguous.any():
                pixels[ambiguous] = _pixels(delta[ambiguous], axes, size, nx, ny)
        total += np.bincount(pixels, weights=weights[part], minlength=len(total))
    return total[:-1].reshape(ny, nx) / area


def _slope(z: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Use one-sided differences next to gaps and at the edge of each row."""
    if z.shape[1] == 1:
        return np.zeros_like(z)
    if np.isfinite(z).all():
        result = np.empty_like(z)
        result[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / (centers[2:] - centers[:-2])
        result[:, 0] = (z[:, 1] - z[:, 0]) / (centers[1] - centers[0])
        result[:, -1] = (z[:, -1] - z[:, -2]) / (centers[-1] - centers[-2])
        return result
    left = np.empty_like(z)
    left[:, 0] = z[:, 0]
    left[:, 1:] = np.where(np.isfinite(z[:, :-1]), z[:, :-1], z[:, 1:])
    right = np.empty_like(z)
    right[:, -1] = z[:, -1]
    right[:, :-1] = np.where(np.isfinite(z[:, 1:]), z[:, 1:], z[:, :-1])
    span = np.zeros_like(z)
    widths = np.diff(centers)
    span[:, 1:] += np.isfinite(z[:, :-1]) * widths
    span[:, :-1] += np.isfinite(z[:, 1:]) * widths
    return np.divide(right - left, span, where=span > 0, out=np.zeros_like(z))


def surface_rgb(
    depth: ImageData,
    *,
    color: Any = (1.0, 1.0, 1.0),
    light: Any = (-0.4, 0.5, 1.0),
    ambient: float = 0.2,
    exaggeration: float = 1.0,
    backend: _Backend = "numpy",
) -> np.ndarray:
    """Shade an orthographic depth image with diffuse light and an ambient floor.

    Parameters
    ----------
    depth : ImageData
        Orthographic distance map in image order [y, x].
    color : array_like, default (1.0, 1.0, 1.0)
        Nonnegative RGB material, one triplet or one per detector pixel.
    light : array_like, default (-0.4, 0.5, 1.0)
        Nonzero direction toward the light in screen coordinates.
    ambient : float, default 0.2
        Diffuse brightness floor from zero to one.
    exaggeration : float, default 1.0
        Vertical slope multiplier for shading.
    backend : {'numpy', 'gpu', 'auto'}, default 'numpy'
        Use NumPy, optional WebGPU or automatic selection for display effects.

    Returns
    -------
    ndarray
        Display RGB intensities in (ny, nx, 3) order.

    See Also
    --------
    first_surface : Supply the measured depth field.

    Notes
    -----
    Depth increases away from the observer. Light points towards the source,
    with axes right, up and towards the observer. Give compatible physical
    lengths on all three axes or omit all units to work in native coordinates.
    A finite neighbour on only one side yields a one-sided slope. An isolated
    sample has zero slope. Missing depths stay black. Supply one nonnegative
    RGB triplet or an aligned (ny, nx, 3) colour array, including linear HDR.

    Examples
    --------
    Illuminate a flat depth field from the observer's direction.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> d = viz.image([[1.0, 1.0], [1.0, 1.0]])
    >>> rgb = viz.surface_rgb(d, color=(1.0, 0.0, 0.0), light=(0, 0, 1))
    >>> assert np.allclose(rgb, [1, 0, 0])
    """
    if not isinstance(depth, ImageData) or not depth.data.size or depth.data.dtype.kind not in "iuf":
        raise ValueError("Supply a nonempty real depth ImageData.")
    ambient = _number(ambient, "ambient", allow_zero=True)
    exaggeration = _number(exaggeration, "exaggeration", allow_zero=True)
    if ambient > 1:
        raise ValueError("Ambient light must be between zero and one.")
    direction = np.asarray(light, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or not direction.any():
        raise ValueError("Supply a finite nonzero light direction.")
    direction = direction / np.max(np.abs(direction))
    direction /= np.linalg.norm(direction)
    material = np.asarray(color, dtype=float)
    if material.shape not in ((3,), (*depth.shape, 3)) or not np.isfinite(material).all() or (material < 0).any():
        raise ValueError("Supply finite nonnegative RGB values for one colour or a matching detector.")

    labels = (depth.x_units, depth.y_units, depth.units)
    target = "kpc" if any(unit_label_for_storage(label) is not None for label in labels) else None
    sx, sy, sz = (factor(label, target, depth.conversion_context) for label in labels)
    x = (depth.x_centers - depth.x_centers[0]) * sx
    y = (depth.y_centers - depth.y_centers[0]) * sy
    z = np.asarray(depth.data, dtype=float)
    valid = np.isfinite(z)
    z = np.where(valid, z, np.nan)
    intensity = None
    if _use_gpu(backend):
        baseline = z.flat[valid.argmax()] if valid.any() else 0.0
        values = np.stack((np.where(valid, z - baseline, 0.0) * sz, valid), axis=-1)
        params = np.array([*direction, ambient, exaggeration])
        intensity = _dispatch(backend, lambda: _gpu.compute(_gpu.SURFACE, z.size, values, x, y, params))
    if intensity is None:
        dx = _slope(z, x) * sz * exaggeration
        dy = _slope(z.T, y).T * sz * exaggeration
        dot = (dx * direction[0] + dy * direction[1] + direction[2]) / np.hypot(np.hypot(dx, dy), 1)
        intensity = np.where(valid, ambient + (1 - ambient) * np.clip(dot, 0, 1), 0)
    return material * intensity.reshape(*depth.shape, 1)


def hdr_rgb(frame: RenderResult, *, white: float = 1.0, backend: _Backend = "numpy") -> np.ndarray:
    """Scale a linear render by the SDR white point without clipping highlights.

    Parameters
    ----------
    frame : RenderResult
        Linear three-channel render in image order.
    white : float, default 1.0
        Positive finite linear intensity corresponding to display white.
    backend : {'numpy', 'gpu', 'auto'}, default 'numpy'
        Use NumPy, optional WebGPU or automatic selection for display effects.

    Returns
    -------
    ndarray
        Linear floating-point RGB array of shape (ny, nx, 3).

    See Also
    --------
    surface_rgb : Shade a measured depth field instead.

    Notes
    -----
    Negative and nonfinite channels become dark. Values above one require
    a compatible display or file format. No transfer curve is applied.

    Divide each valid channel by white. Preserve the input render for photometry.

    Examples
    --------
    Use one detector pixel and twice the reference white in the red channel.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> c = viz.Camera((0, 0, 0), (0, 0, 1), 1, 1, 1)
    >>> frame = viz.RenderResult(c, np.array([[[4.0, 2.0, 0.0]]]), np.ones((1, 1)), np.ones((1, 1)))
    >>> assert np.allclose(viz.hdr_rgb(frame, white=2), [[[2, 1, 0]]])
    """
    white = _number(white, "white")
    if not isinstance(frame, RenderResult):
        raise TypeError("Pass a RenderResult or use observation.to_frame().")
    rgb = np.asarray(frame.rgb)
    if rgb.shape != (*frame.camera.resolution[::-1], 3) or rgb.dtype.kind not in "iuf":
        raise ValueError("Supply real RGB channels matching the camera resolution.")
    rgb = np.where(np.isfinite(rgb), rgb, 0.0)
    if _use_gpu(backend):
        result = _dispatch(backend, lambda: _gpu.compute(_gpu.HDR, rgb.size, rgb, np.array([white])))
        if result is not None:
            return result.reshape(rgb.shape)
    return np.maximum(rgb.astype(float, copy=False), 0.0) / white
