"""Stream complete-source observations onto a single, resumable HDF5 detector."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, overload

import numpy as np
from pynbody import units

from pynbodyext.calculate import Observation, View, VolumeData
from pynbodyext.calculate.store import ExternalFileRef
from pynbodyext.imaging.image import ImageData  # noqa: TC001 - public annotations
from pynbodyext.imaging.volume import Camera, JointScene, RenderResult, StellarLayer, VoronoiVolume
from pynbodyext.imaging.volume.render import _detector_image
from pynbodyext.imaging.volume.stars import _Sources
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import unit_label_for_storage

from ._hdf5 import _dataset
from .scenes import scene

_FORMAT = "pynbodyext.viz/tiles/v1"


@dataclass(frozen=True)
class TileProgress:
    """Track flushed tiles and completion of a single HDF5 detector file.

    Attributes
    ----------
    path : Path
        Path to the HDF5 detector file.
    completed : int
        Number of tiles already flushed.
    total : int
        Total number of detector tiles.

    See Also
    --------
    write_tiles : Continue a partially written observation.

    Notes
    -----
    Check complete before reading. The count includes previously flushed tiles when
    resuming. A checksum reference requires a finished file.

    Examples
    --------
    Let volume and request cover a three by two detector and tmp_path be an empty
    directory.

    >>> from pynbodyext import viz
    >>> p = viz.write_tiles(tmp_path / "a.h5", volume, request, tile_shape=(1, 2), max_tiles=1)
    >>> assert p.completed == 1 and p.total == 4 and not p.complete
    """

    path: Path
    completed: int
    total: int

    @property
    def complete(self) -> bool:
        """Report whether every detector tile has been flushed to the output file."""
        return self.completed == self.total

    def as_ref(self) -> ExternalFileRef:
        """Pin a completed file for HDF5Storage in its parent directory."""
        if not self.complete:
            raise ValueError("Incomplete tiled observation.")
        with self.path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return ExternalFileRef(str(self.path), "application/x-hdf5", self.path.stat().st_size, digest)


def _fingerprint(gas: VolumeData | VoronoiVolume, stars: StellarLayer | None) -> str:
    """Include units, fields, masks, fitted gradients and the stellar layer in identity."""
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        if isinstance(value, Mapping):
            update(sorted(value))
            for key in sorted(value):
                update(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(b"[")
            for item in value:
                update(item)
            digest.update(b"]")
        elif isinstance(value, np.ndarray):
            arr = np.asarray(value)
            if arr.dtype.hasobject:
                raise TypeError("Tile source arrays must have a numerical representation.")
            update((arr.dtype.str, arr.shape, unit_label_for_storage(getattr(value, "units", None))))
            if arr.size and arr.flags.c_contiguous:
                digest.update(arr.data.cast("B"))
            else:
                for block in np.nditer(
                    arr, flags=["external_loop", "buffered", "zerosize_ok"], order="C", buffersize=65536
                ):
                    digest.update(np.asarray(block).tobytes())
            update(np.ma.getmaskarray(value) if np.ma.isMaskedArray(value) else None)
        else:
            digest.update(json.dumps(value.item() if isinstance(value, np.generic) else value).encode() + b"\n")

    if isinstance(gas, VoronoiVolume):
        update(
            (
                gas._index.sites,
                gas._index.side,
                gas._bounds,
                gas._fields,
                {key: model._buffers() for key, model in gas._gradients.items()},
            )
        )
    else:
        update(gas)
    if stars is not None:
        update((stars.positions, stars.rgb))
    return digest.hexdigest()


class _TileStars(StellarLayer):
    """Crop an already projected footprint. Never renormalize at internal tile edges."""

    def __init__(self, sources: _Sources, ny: int, x: slice, y: slice) -> None:
        lo, hi = np.searchsorted(sources.pixel, [x.start * ny, x.stop * ny])
        i, j = np.divmod(sources.pixel[lo:hi], ny)
        keep = (j >= y.start) & (j < y.stop)
        pixels = (i[keep] - x.start) * (y.stop - y.start) + j[keep] - y.start
        self.sources = _Sources(pixels, sources.depth[lo:hi][keep], sources.rgb[lo:hi][keep])

    def _project(self, camera: Camera) -> _Sources:
        return self.sources


def _positive(value: int) -> int:
    if not is_integer(value, 1):
        raise ValueError("Use positive integer tile dimensions, batch_size and max_tiles.")
    return int(value)


def _write_tile(
    f: Any,
    request: View,
    gas: VolumeData | VoronoiVolume,
    projected: _Sources | None,
    x: slice,
    y: slice,
    batch_size: int,
) -> None:
    ny = request.camera.resolution[1]
    # Keep the full global basis and pixel edges even for off-axis windows.
    camera = copy(request.camera)
    u, v = request.camera.edges
    object.__setattr__(camera, "edges", (u[x.start : x.stop + 1], v[y.start : y.stop + 1]))
    local = gas if projected is None else JointScene(gas, _TileStars(projected, ny, x, y))
    result = replace(request, camera=camera).apply(local, batch_size=batch_size)
    for i, (out, *_) in enumerate(request.projections):
        ds = _dataset(f, f"map_{i}")
        image = result.image(out)
        if "units" not in ds.attrs:
            ds.attrs["units"] = unit_label_for_storage(image.units) or ""
        ds[y, x] = image.data
    if result.bands is not None:
        _dataset(f, "rgb")[y, x] = np.stack([band.data for band in result.bands.values()], axis=-1)
        _dataset(f, "coverage")[y, x] = result.coverage
        _dataset(f, "transmittance")[y, x] = result.transmittance


def _layout(f: Any, request: View, h: int, w: int, *, create: bool = False) -> Any:
    """Check storage types before any writes, including when resuming a partial file."""
    nx, ny = request.camera.resolution
    shape = ((ny + h - 1) // h, (nx + w - 1) // w)
    outputs = [f"map_{i}" for i in range(len(request.projections))]
    if request.transfer is not None:
        outputs.extend(("rgb", "coverage", "transmittance"))
    if create:
        f.create_dataset("completed", shape, dtype="?", chunks=True, fletcher32=True)
    completed = _dataset(f, "completed")
    if completed.shape != shape or completed.dtype.kind != "b":
        raise ValueError("Tile completion layout does not match.")
    for name in outputs:
        tail = (3,) if name == "rgb" else ()
        chunks = (min(h, ny), min(w, nx), *tail)
        if create:
            f.create_dataset(name, (ny, nx, *tail), dtype="f8", chunks=chunks, fletcher32=True)
        ds = _dataset(f, name)
        if ds.shape != (ny, nx, *tail) or ds.dtype != np.float64 or ds.chunks != chunks or not ds.fletcher32:
            raise ValueError("Tile output layout does not match.")
    return completed


def write_tiles(
    path: str | Path,
    source: Any,
    request: View,
    *,
    tile_shape: tuple[int, int] = (256, 256),
    resume: bool = False,
    max_tiles: int | None = None,
    batch_size: int = 4096,
) -> TileProgress:
    """Write a measured scene in image-order (rows, columns) tiles, keeping all geometry.

    Parameters
    ----------
    path : str | Path
        Path to the HDF5 detector file.
    source : measured source
        Physical volume in the camera frame, or its Scene adapter.
    request : View
        Projection and optional transfer settings with their camera.
    tile_shape : tuple[int, int], default (256, 256)
        Positive row and column counts per tile.
    resume : bool, default False
        Continue a matching incomplete file.
    max_tiles : int | None, optional
        Positive limit on new tiles in this call. Omit to finish.
    batch_size : int, default 4096
        Maximum rays or query points per batch. Use a positive integer.

    Returns
    -------
    TileProgress
        Flushed tile count, total count and output path.

    See Also
    --------
    read_tiles : Recover a complete observation or read selected pixels.

    Notes
    -----
    Use one writer. With resume=True only matching settings and identical measured
    inputs are accepted. max_tiles limits new work per call. Do not mutate input
    buffers while rendering. Completion bits follow a flush of all tile outputs.

    The tile shape is in array order (ny, nx), opposite to camera resolution.
    Scientific maps retain their units. Rendering stores linear channels.

    Examples
    --------
    Use a measured volume with a three by two detector request and an empty
    directory tmp_path.

    >>> from pynbodyext import viz
    >>> p = tmp_path / "rays.h5"
    >>> a = viz.write_tiles(p, volume, request, tile_shape=(1, 2), max_tiles=1)
    >>> b = viz.write_tiles(p, volume, request, tile_shape=(1, 2), resume=True)
    >>> assert not a.complete and b.complete and b.completed == 4
    """
    import h5py

    if not isinstance(request, View) or not isinstance(resume, bool):
        raise TypeError("Supply a View and a Boolean resume flag.")
    request._check_outputs()
    if not isinstance(tile_shape, (list, tuple)) or len(tile_shape) != 2:
        raise ValueError("Use (rows, columns) for tile_shape.")
    h, w = map(_positive, tile_shape)
    batch_size = _positive(batch_size)
    if max_tiles is not None:
        max_tiles = _positive(max_tiles)
    backend = scene(source)._backend
    gas, stars = (backend.gas, backend.stars) if isinstance(backend, JointScene) else (backend, None)
    if not isinstance(gas, (VolumeData, VoronoiVolume)):
        raise TypeError("Tile a measured Cartesian or Voronoi scene.")
    settings = json.dumps(
        {
            "request": request.to_dict(),
            "tile_shape": (h, w),
            "geometry": "cartesian" if isinstance(gas, VolumeData) else "voronoi",
            "source": _fingerprint(gas, stars),
        },
        sort_keys=True,
        allow_nan=False,
    )
    nx, ny = request.camera.resolution
    path = Path(path).absolute()
    with h5py.File(path, "r+" if resume else "x") as f:
        if resume:
            if f.attrs.get("viz_format") != _FORMAT or f.attrs.get("settings") != settings:
                raise ValueError("Tile settings or source do not match the stored observation.")
        else:
            f.attrs.update(viz_format=_FORMAT, settings=settings, complete=False)
        completed = _layout(f, request, h, w, create=not resume)
        count = int(np.count_nonzero(completed[...]))
        initial = count
        projected = stars._project(request.camera) if stars is not None and request.transfer is not None else None
        for row, col in np.ndindex(completed.shape):
            if max_tiles is not None and count - initial >= max_tiles:
                break
            if completed[row, col]:
                continue
            y = slice(row * h, min((row + 1) * h, ny))
            x = slice(col * w, min((col + 1) * w, nx))
            _write_tile(f, request, gas, projected, x, y, batch_size)
            f.flush()
            completed[row, col] = True
            f.flush()
            count += 1
        if count == completed.size and not f.attrs["complete"]:
            f.attrs.modify("complete", True)
        return TileProgress(path, count, completed.size)


def _header(f: Any) -> tuple[View, str]:
    if f.attrs.get("viz_format") != _FORMAT:
        raise ValueError("Expected a tiled observation.")
    if not f.attrs.get("complete", False):
        raise ValueError("Incomplete tiled observation.")
    settings = json.loads(f.attrs["settings"])
    request = View.from_dict(settings["request"])
    completed = _layout(f, request, *settings["tile_shape"])
    if not all(np.all(completed[part]) for part in completed.iter_chunks()):
        raise ValueError("Incomplete tiled observation.")
    return request, settings["geometry"]


def _read_tiles(f: Any) -> Observation:
    request, geometry = _header(f)
    camera = request.camera
    images = {}
    for i, (out, statistic, *_) in enumerate(request.projections):
        ds = _dataset(f, f"map_{i}")
        label = ds.attrs["units"]
        images[out] = _detector_image(camera, ds[...], statistic, units.Unit(label) if label else units.NoUnit())
    frame = None
    if request.transfer is not None:
        frame = RenderResult(
            camera, _dataset(f, "rgb")[...], _dataset(f, "transmittance")[...], _dataset(f, "coverage")[...]
        )
    return request._result(images, frame, geometry=geometry)


@dataclass(frozen=True, eq=False)
class TileWindow:
    """Selected maps or linear bands in image order, with the original detector.

    Attributes
    ----------
    camera : Camera
        Detector pose, extent and (nx, ny) resolution. Bare lengths are kpc.
    geometry : str
        Source geometry label retained from the observation.
    region : tuple of slice
        Detector row and column bounds before subsampling.
    level : int
        Preview exponent. A stride of 2**level starts at level zero.
    images : dict[str, ImageData]
        Selected detector maps with their measured units.
    bands : dict[str, ImageData]
        Selected linear channels before display stretching.

    See Also
    --------
    read_tiles : Select measured pixels and bands from disk.

    Notes
    -----
    Level zero retains each pixel. Higher levels display the lower-left
    sample in each block, including truncated blocks at the image edge.
    Use pixel() to recover the original detector index of that sample.

    Examples
    --------
    Use a completed 3 by 2 detector file path with a column map.

    >>> from pynbodyext import viz
    >>> w = viz.read_tiles(path, fields=["column"], level=1)
    >>> assert w.image("column").data.shape == (1, 2) and w.pixel(1, 0) == (2, 0)
    """

    camera: Camera
    geometry: str
    region: tuple[slice, slice]
    level: int
    images: dict[str, ImageData]
    bands: dict[str, ImageData]

    def image(self, name: str) -> ImageData:
        """Return the named scalar map for this detector window."""
        return self.images[name]

    def band(self, name: str) -> ImageData:
        """Return the named band image for this detector window."""
        return self.bands[name]

    def pixel(self, x: int, y: int) -> tuple[int, int]:
        """Convert a local display index to a global detector (x, y) index."""

        def index(i: int, part: slice) -> int:
            if isinstance(i, (bool, np.timedelta64)) or not isinstance(i, (int, np.integer)) or i < 0:
                raise ValueError("Expected a nonnegative integer pixel index.")
            original = part.start + int(i) * (1 << self.level)
            if original >= part.stop:
                raise ValueError("Pixel lies outside this detector window.")
            return original

        return index(x, self.region[1]), index(y, self.region[0])


def _window(
    f: Any, region: tuple[slice, ...] | None, fields: Sequence[str] | None, bands: Sequence[str] | None, level: int
) -> TileWindow:
    request, geometry = _header(f)
    camera = request.camera
    nx, ny = camera.resolution
    if region is None:
        region = (slice(None), slice(None))
    if len(region) != 2 or any(not isinstance(s, slice) or s.step not in (None, 1) for s in region):
        raise ValueError("Use two forward slices in (row, column) order.")
    if isinstance(level, (bool, np.timedelta64)) or not isinstance(level, (int, np.integer)) or not 0 <= level <= 62:
        raise ValueError("Choose an integer preview level from 0 to 62.")
    step = 1 << int(level)

    def axis(s: slice, n: int, edges: np.ndarray) -> tuple[slice, np.ndarray]:
        lo, hi, _ = s.indices(n)
        if lo >= hi:
            raise ValueError("Choose a nonempty detector window.")
        return slice(lo, hi, step if step > 1 else None), np.r_[np.asarray(edges)[lo:hi:step], float(edges[hi])]

    rows, y = axis(region[0], ny, camera.edges[1])
    cols, x = axis(region[1], nx, camera.edges[0])
    idx = {name: i for i, (name, *_) in enumerate(request.projections)}
    rgb = request.bands if request.transfer is not None else ()
    if fields is None and bands is None:
        fields, bands = tuple(idx), rgb
    for names, available in ((fields, idx), (bands, rgb)):
        if names is not None and (
            isinstance(names, str) or len(set(names)) != len(names) or any(key not in available for key in names)
        ):
            raise ValueError("Choose distinct available map names or band names.")
    if not fields and not bands:
        raise ValueError("Select at least one output.")

    def image(values: np.ndarray, label: str, unit: Any = None) -> ImageData:
        return _detector_image(camera, values, label, unit, edges=(x, y))

    images = {}
    for name in fields or ():
        ds = _dataset(f, f"map_{idx[name]}")
        unit = ds.attrs["units"]
        images[name] = image(
            ds[rows, cols], request.projections[idx[name]][1], units.Unit(unit) if unit else units.NoUnit()
        )
    channels = {name: image(_dataset(f, "rgb")[rows, cols, rgb.index(name)], name) for name in bands or ()}
    return TileWindow(
        camera, geometry, (slice(rows.start, rows.stop), slice(cols.start, cols.stop)), int(level), images, channels
    )


@overload
def read_tiles(
    path: str | Path, *, fields: None = ..., bands: None = ..., region: None = ..., level: None = ...
) -> Observation: ...


@overload
def read_tiles(
    path: str | Path,
    *,
    fields: Sequence[str],
    bands: Sequence[str] | None = ...,
    region: tuple[slice, slice] | None = ...,
    level: int | None = ...,
) -> TileWindow: ...


@overload
def read_tiles(
    path: str | Path,
    *,
    fields: None = ...,
    bands: Sequence[str],
    region: tuple[slice, slice] | None = ...,
    level: int | None = ...,
) -> TileWindow: ...


@overload
def read_tiles(
    path: str | Path, *, fields: None = ..., bands: None = ..., region: tuple[slice, slice], level: int | None = ...
) -> TileWindow: ...


@overload
def read_tiles(
    path: str | Path, *, fields: None = ..., bands: None = ..., region: None = ..., level: int
) -> TileWindow: ...


def read_tiles(
    path: str | Path,
    *,
    fields: Sequence[str] | None = None,
    bands: Sequence[str] | None = None,
    region: tuple[slice, slice] | None = None,
    level: int | None = None,
) -> Observation | TileWindow:
    """Open a completed detector, optionally reading only selected datasets and pixels.

    Parameters
    ----------
    path : str | Path
        Path to the HDF5 detector file.
    fields : Sequence[str] | None, optional
        Named science maps to include. Omit both selectors to include all.
    bands : Sequence[str] | None, optional
        Named linear bands to include. Omit both selectors to include all.
    region : tuple[slice, slice] | None, optional
        Row and column slices in full detector coordinates.
    level : int | None, optional
        Preview exponent. A stride of 2**level starts at level zero.

    Returns
    -------
    Observation or TileWindow
        Complete measured observation or selected detector pixels in [y, x]
        order.

    See Also
    --------
    TileBrowser : Inspect subsampled regions interactively.

    Notes
    -----
    With no options this returns a full Observation as before. A selection
    returns a TileWindow. Use region=(rows, columns) and level=0 for exact
    pixel data. Higher levels subsample by 2**level for quick previews.

    A preview samples the lower-left pixel per block without averaging. Use level
    zero for quantitative work. Supplying just one kind of output excludes the
    other kind.

    Examples
    --------
    Let path contain a completed column projection with at least two columns.

    >>> from pynbodyext import viz
    >>> w = viz.read_tiles(path, fields=["column"], region=(slice(0, 1), slice(1, 2)))
    >>> assert w.image("column").data.shape == (1, 1) and w.pixel(0, 0) == (1, 0)
    """
    import h5py

    with h5py.File(path, "r") as f:
        if fields is None and bands is None and region is None and level is None:
            return _read_tiles(f)
        return _window(f, region, fields, bands, 0 if level is None else level)
