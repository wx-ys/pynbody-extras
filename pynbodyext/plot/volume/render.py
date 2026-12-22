"""Ordered emission and attenuation through shared Cartesian camera rays."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.util.camera import Camera
from pynbodyext.util.rays import _geometry, _prepare, _segments

from . import transfer as _transfer
from .transfer import TransferFunction

_Segments = tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, slots=True, eq=False)
class RenderResult:
    """Linear RGB radiance, transmittance and valid path fraction in image order.

    The arrays have shape (ny, nx), with a final three channels on rgb.
    The first row corresponds to the lower vertical edge. The visual
    response is illustrative and is independent of scientific projections.
    """

    camera: Camera
    rgb: np.ndarray
    transmittance: np.ndarray
    coverage: np.ndarray

    def to_rgb(self, *, white: float = 1.0, softening: float | None = None) -> np.ndarray:
        """Return display intensities in [0, 1], preserving hue below clipping.

        Use a fixed positive white point for every frame. If softening is
        given, stretch the peak channel with asinh at this linear scale.
        The linear radiance is left untouched.
        """
        if not np.isfinite(white) or white <= 0:
            raise ValueError("white must be finite and positive.")
        if softening is None:
            return np.clip(self.rgb / white, 0, 1)
        if not np.isfinite(softening) or softening <= 0:
            raise ValueError("softening must be finite and positive.")
        peak = self.rgb.max(axis=-1, keepdims=True)
        tone = np.arcsinh(peak / softening) / np.arcsinh(white / softening)
        gain = np.divide(tone, peak, out=np.zeros_like(peak), where=peak > 0)
        return np.clip(self.rgb * gain, 0, 1)

    def draw(self, ax: Any = None, *, white: float = 1.0, softening: float | None = None, **kwargs: Any) -> Any:
        """Draw on an optional Matplotlib Axes and return its RGB image artist.

        Orthographic edges are in kpc. Perspective edges are tangent-plane
        coordinates. Supply white and softening as in to_rgb. Other options
        are forwarded to imshow.
        """
        if ax is None:
            from matplotlib import pyplot as plt

            ax = plt.gca()
        x, y = self.camera.edges
        extent = (float(x[0]), float(x[-1]), float(y[0]), float(y[-1]))
        return ax.imshow(self.to_rgb(white=white, softening=softening), origin="lower", extent=extent, **kwargs)


def render(
    grid: Mapping[str, Any], camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096
) -> RenderResult:
    """Render aligned scalar fields, gathering each batch's ordered chords once.

    Supply a Cartesian grid with axes and edges in bin order or a mapping
    of aligned deposits keyed by the transfer's field names. Bare lengths
    are in kpc. A constant transfer without field inputs uses just the grid
    geometry. Empty rays transmit all light, emit nothing and have zero
    coverage. Missing samples remain transparent and reduce coverage.
    """
    names = transfer.fields
    if names:
        source = _prepare(grid, names[0], names[1:])
    else:
        axes, edges, include, periodic = _geometry(grid)
        source = {"axes": axes, "edges": edges, "include_rightmost": include, "periodic": periodic}
    # Parallel, axis-aligned rays share depth crossings. Keep the broadcast
    # path in that case, and use the native projector's traversal otherwise.
    parallel = camera.projection == "orthographic" and np.count_nonzero(camera.normal) == 1
    kernel = None if parallel else _transfer._volume_kernel("grid_segments")
    order = tuple("xyz".index(axis) for axis in source["axes"])

    def segments(first: int, stop: int) -> _Segments:
        if kernel is not None:
            start, end = camera.rays(first, stop)
            result = kernel(source["edges"], order, source["include_rightmost"], source["periodic"], start, end)
            if result is not None:
                idx, lengths, offsets, distances = result
                return tuple(idx), lengths, offsets, distances
        return _segments(source, camera, first, stop)

    return _render_batches(camera, transfer, batch_size, source, segments)


def _render_batches(
    camera: Camera,
    transfer: TransferFunction,
    batch_size: int,
    fields: Mapping[str, Any],
    segments: Callable[[int, int], _Segments],
) -> RenderResult:
    """Collect ordered segments in bounded batches and transpose the frame to image order."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    names = transfer.fields
    nx, ny = camera.resolution
    rgb = np.empty((nx * ny, 3))
    trans = np.empty(nx * ny)
    coverage = np.empty(nx * ny)
    for first in range(0, nx * ny, int(batch_size)):
        stop = min(nx * ny, first + int(batch_size))
        idx, lengths, offsets, distances = segments(first, stop)
        samples = {name: SimArray(np.asarray(fields[name])[idx], fields[name].units, copy=False) for name in names}
        rgb[first:stop], trans[first:stop], valid = transfer.compose(samples, lengths, offsets)
        coverage[first:stop] = np.clip(valid / distances, 0, 1)
    return RenderResult(
        camera, rgb.reshape(nx, ny, 3).swapaxes(0, 1), trans.reshape(nx, ny).T, coverage.reshape(nx, ny).T
    )
