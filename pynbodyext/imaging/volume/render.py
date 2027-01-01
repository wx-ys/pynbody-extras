"""Ordered emission and attenuation through shared Cartesian camera rays."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np
from pynbody.array import SimArray

from pynbodyext.imaging.image import ImageData
from pynbodyext.util._integers import is_integer
from pynbodyext.util.camera import Camera
from pynbodyext.util.rays import _geometry, _prepare, _segments, grid_camera_frame

from . import transfer as _transfer
from .multiband import MultibandImage, _rgb_names, _to_rgb
from .stars import StellarLayer
from .transfer import TransferFunction

_Segments = tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray, np.ndarray]
_Reconstructor = Callable[[int, int, _Segments], tuple[dict[str, SimArray], np.ndarray, np.ndarray]]
_Collector = Callable[[int, int, _Segments, Mapping[str, SimArray]], None]


def _check_batch_size(batch_size: int) -> None:
    if not is_integer(batch_size, 1):
        raise ValueError("batch_size must be a positive integer.")


def _detector_image(
    camera: Camera,
    data: np.ndarray,
    label: str,
    units: Any = None,
    *,
    edges: tuple[np.ndarray, np.ndarray] | None = None,
) -> ImageData:
    """Attach detector geometry to rows of pixels, optionally cropped to a window."""
    x, y = camera.edges if edges is None else edges
    return ImageData(
        data=data,
        x_edges=x,
        y_edges=y,
        x_units=camera.edges[0].units,
        y_units=camera.edges[1].units,
        x_label=camera.axes[0],
        y_label=camera.axes[1],
        label=label,
        units=units,
    )


@dataclass(frozen=True, slots=True, eq=False)
class RenderResult:
    """Linear RGB radiance, transmittance and valid path fraction in image order.

    Attributes
    ----------
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    rgb : ndarray
        Linear colour channels in (ny, nx, 3) order.
    transmittance : ndarray
        Surviving fraction of background light in [y, x] order.
    coverage : ndarray
        Fraction of ray length with valid support in [y, x] order.

    See Also
    --------
    MultibandImage : Process individual linear bands.

    Notes
    -----
    The arrays have shape (ny, nx), with a final three channels on rgb.
    The first row corresponds to the lower vertical edge. The visual
    response is illustrative and is independent of scientific projections.

    Transmittance is the surviving background fraction. Coverage measures the path
    fraction supplying valid inputs. A transparent emitting layer can have full
    coverage.

    Examples
    --------
    Use camera and a measured gas volume covering its entire depth.

    >>> from pynbodyext.imaging.volume import RenderResult
    >>> import numpy as np
    >>> from pynbodyext.imaging.volume import TransferFunction
    >>> f = gas.render(camera, TransferFunction().constant(color=(1, 0, 0)))
    >>> assert isinstance(f, RenderResult) and np.allclose(f.transmittance, 1) and np.allclose(f.coverage, 1)
    """

    camera: Camera
    rgb: np.ndarray
    transmittance: np.ndarray
    coverage: np.ndarray

    _viz_kind: ClassVar[str] = "render_frame_v1"

    def to_dict(self) -> dict[str, Any]:
        """Expose all linear products and their camera for the portable value codec."""
        return {"camera": self.camera, "rgb": self.rgb, "transmittance": self.transmittance, "coverage": self.coverage}

    def multiband(self, bands: Sequence[str] = ("R", "G", "B")) -> MultibandImage:
        """Expose the three linear RGB channels as named, uncalibrated ImageData views.

        Supply the names in RGB order, e.g. ``frame.multiband(("i", "r", "g"))``.
        Camera axes use kpc or perspective tangent-plane coordinates.
        """
        names = _rgb_names(bands)
        if len(set(names)) != 3:
            raise ValueError("Supply three distinct band names.")
        return MultibandImage(
            {name: _detector_image(self.camera, self.rgb[..., k], name) for k, name in enumerate(names)}
        )

    def to_rgb(self, *, white: float = 1.0, softening: float | None = None) -> np.ndarray:
        """Return display intensities in [0, 1], preserving hue below clipping.

        Use a fixed positive white point for every frame. If softening is
        given, stretch the peak channel with asinh at this linear scale.
        The linear radiance is left untouched.
        """
        return _to_rgb(self.rgb[..., 0], self.rgb[..., 1], self.rgb[..., 2], white=white, softening=softening)

    def draw(self, ax: Any = None, *, white: float = 1.0, softening: float | None = None, **kwargs: Any) -> Any:
        """Draw on an optional Matplotlib Axes and return its RGB image artist.

        Orthographic edges are in kpc. Perspective edges are tangent-plane
        coordinates. Supply white and softening as in to_rgb. Other options
        are forwarded to imshow.
        """
        from pynbodyext.imaging._display import draw_frame

        return draw_frame(self, ax, white=white, softening=softening, **kwargs)


class _GasScene(Protocol):
    def render(
        self, camera: Camera, transfer: TransferFunction, /, *, batch_size: int, stars: StellarLayer
    ) -> RenderResult: ...


@dataclass(frozen=True, slots=True)
class JointScene:
    """Bind stars to a gas volume for camera paths or timed snapshot loaders.

    Attributes
    ----------
    gas : renderable gas volume
        Gas in the same physical frame as the point sources.
    stars : StellarLayer
        Source positions and intrinsic detector signals in the gas frame.

    See Also
    --------
    StellarLayer : Prepare co-registered point sources.

    Notes
    -----
    Gas determines foreground attenuation integrated up to each emitter. The linear
    signal must already include any desired distance scaling. Scattering is outside
    this transfer model.

    Examples
    --------
    With transparent gas and a camera containing (1, 1, 1) kpc, sum the signal of
    one star.

    >>> from pynbodyext.imaging.volume import JointScene
    >>> import numpy as np
    >>> from pynbodyext.imaging.volume import StellarLayer, TransferFunction
    >>> stars = StellarLayer([[1, 1, 1]], [[3, 1, 0]])
    >>> tf = TransferFunction().constant(color=(0, 0, 0))
    >>> m = JointScene(gas, stars).render(camera, tf)
    >>> assert np.allclose(m.rgb.sum(axis=(0, 1)), [3, 1, 0])
    """

    gas: _GasScene
    stars: StellarLayer

    def render(self, camera: Camera, transfer: TransferFunction, *, batch_size: int = 4096) -> RenderResult:
        """Render point emission through the gas in front of each source."""
        return self.gas.render(camera, transfer, batch_size=batch_size, stars=self.stars)


def _entry_depths(grid: Mapping[str, Any], camera: Camera, first: int, stop: int) -> np.ndarray:
    """Distance to the first hit in a clipped Cartesian box. Ignore rays without hits."""
    a, b = camera.rays(first, stop)
    delta = b - a
    t = np.zeros(len(a))
    for name, edge in zip(grid["axes"], grid["edges"], strict=True):
        axis = "xyz".index(name)
        d = delta[:, axis]
        face = np.where(d > 0, edge[0], edge[-1])
        t = np.maximum(t, np.divide(face - a[:, axis], d, out=np.zeros_like(d), where=d != 0))
    return t * np.linalg.norm(delta, axis=1)


def render(
    grid: Mapping[str, Any],
    camera: Camera,
    transfer: TransferFunction,
    *,
    batch_size: int = 4096,
    stars: StellarLayer | None = None,
) -> RenderResult:
    """Render aligned scalar fields, gathering each batch's ordered chords once.

    Parameters
    ----------
    grid : Mapping
        Cartesian scalar fields with physical axes and edges, or aligned
        deposits.
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    transfer : TransferFunction
        Gas and dust layers to integrate along each ray.
    batch_size : int, default 4096
        Maximum rays or query points per batch. Use a positive integer.
    stars : StellarLayer | None, optional
        Optional aligned point sources, attenuated by foreground material.

    Returns
    -------
    RenderResult
        Linear RGB, transmittance and support in detector [y, x] order.

    See Also
    --------
    TransferFunction : Choose extinction and emission coefficients.

    Notes
    -----
    Supply a Cartesian grid with axes and edges in bin order or a mapping
    of aligned deposits keyed by the transfer's field names. Bare lengths
    are in kpc. A constant transfer without field inputs uses just the grid
    geometry. Empty rays transmit all light, emit nothing and have zero
    coverage. Missing samples remain transparent and reduce coverage.

    A uniform slab of depth L and extinction k transmits exp(-k L). Contributions
    from more distant emitters are reduced by intervening optical depth. Coverage
    is tracked separately.

    Examples
    --------
    Use a single Cartesian cell of width 2 kpc and a camera with matching depth and
    centre (1, 1, 1) kpc.

    >>> from pynbodyext.imaging.volume import render
    >>> import numpy as np
    >>> from pynbodyext.imaging.volume import TransferFunction
    >>> from pynbody.array import SimArray
    >>> edges = tuple(SimArray([0.0, 2.0], "kpc") for i in range(3))
    >>> grid = dict(axes=tuple("xyz"), edges=edges, rho=SimArray(np.ones((1, 1, 1)), "1"))
    >>> tf = TransferFunction().constant(color=(1, 0, 0))
    >>> frame = render(grid, camera, tf)
    >>> assert np.allclose(frame.rgb, [2, 0, 0])
    """
    names = transfer.fields
    if names:
        source = _prepare(grid, names[0], names[1:])
    else:
        axes, edges, include, periodic = _geometry(grid)
        source = {"axes": axes, "edges": edges, "include_rightmost": include, "periodic": periodic}
    return _render_batches(
        camera,
        transfer,
        batch_size,
        source,
        _grid_trace(source, camera),
        stars=stars,
        clipped_grid=None if source["periodic"] else source,
    )


def _grid_trace(source: Mapping[str, Any], camera: Camera) -> Callable[[int, int], _Segments]:
    """Select the ordered Cartesian traversal once for a camera."""
    source, camera = grid_camera_frame(source, camera)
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

    return segments


def _render_batches(
    camera: Camera,
    transfer: TransferFunction,
    batch_size: int,
    fields: Mapping[str, Any],
    segments: Callable[[int, int], _Segments],
    *,
    stars: StellarLayer | None = None,
    clipped_grid: Mapping[str, Any] | None = None,
    reconstruct: _Reconstructor | None = None,
    collect: _Collector | None = None,
) -> RenderResult:
    """Collect ordered segments in bounded batches and transpose the frame to image order."""
    _check_batch_size(batch_size)
    names = transfer.fields
    nx, ny = camera.resolution
    rgb = np.empty((nx * ny, 3))
    trans = np.empty(nx * ny)
    coverage = np.empty(nx * ny)
    sources = stars._project(camera) if stars is not None else None
    for first in range(0, nx * ny, int(batch_size)):
        stop = min(nx * ny, first + int(batch_size))
        batch = segments(first, stop)
        idx, lengths, offsets, distances = batch
        if reconstruct is None:
            samples = {name: SimArray(np.asarray(fields[name])[idx], fields[name].units, copy=False) for name in names}
            if collect is not None:
                collect(first, stop, batch, samples)
        else:
            # Physical moments use the original chords. Midpoint subdivision
            # and attenuation are specific to the visual transfer function.
            if collect is not None:
                collect(first, stop, batch, {})
            samples, lengths, offsets = reconstruct(first, stop, batch)
        if sources is None:
            rgb[first:stop], trans[first:stop], valid = transfer.compose(samples, lengths, offsets)
        else:
            rgb[first:stop], trans[first:stop], valid, opacity = transfer._integrate(samples, lengths, offsets)
            opacity = transfer._stellar_opacity(samples, opacity)
            entry = _entry_depths(clipped_grid, camera, first, stop) if clipped_grid is not None else None
            sources.add(first, rgb[first:stop], lengths, offsets, opacity, entry)
        coverage[first:stop] = np.clip(valid / distances, 0, 1)
    if camera.projection == "fisheye":
        invalid = ~camera.valid_pixels.ravel()
        rgb[invalid], trans[invalid], coverage[invalid] = 0.0, 1.0, 0.0
    return RenderResult(
        camera, rgb.reshape(nx, ny, 3).swapaxes(0, 1), trans.reshape(nx, ny).T, coverage.reshape(nx, ny).T
    )
