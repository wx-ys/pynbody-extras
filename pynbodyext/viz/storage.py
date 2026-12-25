"""Explicit, versioned HDF5 storage for visual products alongside ordinary ResultStore records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import Observation, VolumeData, VoronoiData
from pynbodyext.calculate.store import ExternalFileRef, ValueCodec
from pynbodyext.imaging.image import ImageData
from pynbodyext.imaging.volume import MultibandImage, RenderResult
from pynbodyext.products.field_products import read_fields, write_fields
from pynbodyext.util.arrays import unit_label_for_storage

from . import tiles
from ._hdf5 import _dataset
from .grid_io import write_grid

if TYPE_CHECKING:
    from collections.abc import Sequence

_FORMAT = "pynbodyext.viz/v1"
_MEDIA = "application/x-hdf5"
_GEOMETRY = ("axes", "edges", "periodic", "include_rightmost")
_Region = tuple[slice, ...]


class _Manifest(ValueCodec):
    """Extract numerical buffers before the inline codec can convert them to base64."""

    def __init__(self) -> None:
        super().__init__(portable_only=True)
        self.buffers: list[np.ndarray] = []

    def _encode_array(self, value: np.ndarray) -> dict[str, Any]:
        # Zero-dimensional settings (e.g. a mask fill value) stay inline.
        # A spatial selection must only slice the associated data and mask.
        if not value.ndim or value.dtype.kind not in "biufc":
            return super()._encode_array(value)
        self.buffers.append(value)
        return {
            "__kind": "dataset",
            "index": len(self.buffers) - 1,
            "units": unit_label_for_storage(getattr(value, "units", None)),
        }


class _Reader(ValueCodec):
    """Rebuild one product from local numeric datasets using only portable constructors."""

    def __init__(self, file: Any, region: _Region | None) -> None:
        super().__init__(portable_only=True)
        self.file = file
        self.region = region

    def _decode(self, data: dict[str, Any]) -> Any:
        if data.get("__kind") != "dataset":
            return super()._decode(data)
        index = data["index"]
        if type(index) is not int or index < 0:
            raise ValueError("Invalid dataset index.")
        ds = _dataset(self.file, f"array_{index}")
        if self.region is not None:
            if len(self.region) != ds.ndim or any(
                not isinstance(i, slice) or i.step not in (None, 1) for i in self.region
            ):
                raise ValueError("Use one contiguous forward slice per array dimension.")
            values = ds[self.region]
        else:
            values = np.asarray(ds[()])
        return SimArray(values, data["units"], copy=False) if data["units"] is not None else values


def _grid_fields(value: VolumeData) -> tuple[str, ...]:
    return tuple(k for k in value if k not in _GEOMETRY)


def _size(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, (VolumeData, VoronoiData)):
        return sum(a.nbytes for a in value.values() if isinstance(a, np.ndarray))
    if isinstance(value, ImageData):
        return value.data.nbytes
    if isinstance(value, MultibandImage):
        return sum(_size(image) for image in value.values())
    if isinstance(value, Observation):
        return sum(_size(v) for v in value.images.values()) + sum(
            _size(v) for v in (value.bands, value.transmittance, value.coverage) if v is not None
        )
    if isinstance(value, RenderResult):
        return value.rgb.nbytes + value.transmittance.nbytes + value.coverage.nbytes
    raise TypeError("Expected a numerical array or visual product.")


def _supported(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "biufc" and not hasattr(type(value), "_field_payload")
    return isinstance(value, (VolumeData, VoronoiData, Observation, ImageData, MultibandImage, RenderResult))


def _write_arrays(value: Any, path: Path) -> None:
    import h5py

    manifest = _Manifest()
    encoded = json.dumps(manifest.encode(value), allow_nan=False).encode("utf-8")
    with h5py.File(path, "x") as f:
        f.attrs["viz_format"] = _FORMAT
        f.create_dataset("structure", data=np.frombuffer(encoded, dtype="u1"))
        for index, buf in enumerate(manifest.buffers):
            options = {"chunks": True, "fletcher32": True} if buf.ndim and buf.size else {}
            f.create_dataset(f"array_{index}", data=np.asarray(buf), **options)
        f.attrs["complete"] = True


def _read_data(path: Path, region: _Region | None, fields: Sequence[str] | None) -> Any:
    import h5py

    with h5py.File(path, "r") as f:
        if not f.attrs.get("complete", False):
            raise ValueError("Incomplete HDF5 product.")
        if f.attrs.get("viz_format") == tiles._FORMAT:
            if fields is not None or region is not None:
                return tiles._window(f, region, fields, None, 0)
            return tiles._read_tiles(f)
        if f.attrs.get("viz_format") == _FORMAT:
            if fields is not None:
                raise ValueError("Field selection requires a Cartesian grid.")
            structure = json.loads(_dataset(f, "structure")[:].tobytes())
            if region is not None and structure.get("__kind") not in ("dataset", "masked_array_v1"):
                raise ValueError("Region selection requires a Cartesian grid or a plain array.")
            return _Reader(f, region).decode(structure)
        available = tuple(f.attrs["product_fields"])
        if fields is not None and (isinstance(fields, str) or not set(fields).issubset(available)):
            raise ValueError("Select stored grid fields by name.")
        for name in (*(fields or available), "axis0_edges", "axis1_edges", "axis2_edges"):
            _dataset(f, name)
    product = read_fields(path, region=region, fields=fields)
    return VolumeData({key: product[key] for key in (*_GEOMETRY, *product["fields"])})


class HDF5Storage(ValueCodec):
    """Opt into local HDF5 files for large numerical results in a trusted directory.

    Parameters
    ----------
    directory : str | Path
        Directory for local data files, shared by writers and readers.
    threshold_bytes : int, default 67108864
        Nonnegative externalization threshold for supported products.
    verify_checksum : bool, default True
        Check the content digest on each read, including region reads.
    portable_only : bool, default False
        Reject nonportable values that would require Python-specific
        serialization.

    Returns
    -------
    HDF5Storage
        Codec that can explicitly write a product and read its reference.

    See Also
    --------
    load : Resolve a pinned database result with this codec.

    Notes
    -----
    Pass as the codec of Database or InMemoryResultStore. The default threshold
    is 64 MiB of array data. Zero externalizes even small visual results.
    A normal encode() stays inline. Each store operation creates a new file.
    Back up the directory with its database and retain historical files.

    Full checksum verification is on by default. Pass verify_checksum=False to
    read a small region without scanning the whole file when the directory is
    immutable and trusted. Size and location are always checked.

    Examples
    --------
    Use an empty temporary directory tmp_path and a measured Cartesian volume.

    >>> from pynbodyext import viz
    >>> import numpy as np
    >>> store = viz.HDF5Storage(tmp_path, threshold_bytes=0)
    >>> ref = store.write(volume)
    >>> assert np.array_equal(store.read(ref)["rho"], volume["rho"])
    """

    def __init__(
        self,
        directory: str | Path,
        *,
        threshold_bytes: int = 64 << 20,
        verify_checksum: bool = True,
        portable_only: bool = False,
    ) -> None:
        super().__init__(portable_only=portable_only)
        if type(threshold_bytes) is not int or threshold_bytes < 0:
            raise ValueError("threshold_bytes must be a nonnegative integer.")
        if type(verify_checksum) is not bool:
            raise TypeError("verify_checksum must be a Boolean.")
        self.directory = Path(directory).resolve()
        self.threshold_bytes = threshold_bytes
        self.verify_checksum = verify_checksum

    def encode_result(self, value: Any) -> dict[str, Any]:
        """Encode result values recursively, writing eligible products at or above the threshold to HDF5."""
        if type(value) is dict:
            return {"__kind": "dict", "items": self._encode_dict(value, results=True)}
        if not _supported(value) or _size(value) < self.threshold_bytes:
            return self.encode(value)
        return {"__kind": "viz_hdf5_v1", "descriptor": self.write(value)._to_payload()}

    def _decode(self, data: dict[str, Any]) -> Any:
        if data.get("__kind") == "viz_hdf5_v1":
            return self.read(ExternalFileRef._from_payload(data["descriptor"]))
        return super()._decode(data)

    def write(self, value: Any) -> ExternalFileRef:
        """Persist a detached visual value or array directly, independent of SQL."""
        if not _supported(value):
            raise TypeError("Supply a numeric array, volume, image, multiband image, observation or frame.")
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"viz-{uuid4().hex}.h5"
        if isinstance(value, VolumeData):
            write_fields(value, path, fields=_grid_fields(value))
        else:
            _write_arrays(value, path)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        return ExternalFileRef(str(path), _MEDIA, path.stat().st_size, digest)

    def write_grid(self, source: Any, **options: Any) -> ExternalFileRef:
        """Stream a measured mesh into a new file with the options of viz.write_grid."""
        return write_grid(self.directory / f"viz-{uuid4().hex}.h5", source, **options)

    def read(self, ref: ExternalFileRef, *, region: _Region | None = None, fields: Sequence[str] | None = None) -> Any:
        """Read a verified version.

        A Cartesian crop has finite new boundaries.
        """
        path = Path(ref.uri)
        if not path.is_absolute() or path.resolve().parent != self.directory or path.is_symlink():
            raise ValueError("The file must be in the configured HDF5Storage directory.")
        if ref.media_type != _MEDIA or ref.size_bytes is None or ref.sha256 is None:
            raise ValueError("Expected a complete visualization HDF5 descriptor.")
        check = ref.inspect(verify_checksum=self.verify_checksum)
        if check.status == "missing":
            raise FileNotFoundError(path)
        if check.status != "available":
            raise ValueError(f"Stored visualization file changed ({check.reason}): {path}")
        return _read_data(path, region, fields)


def load(db: Any, ref: Any, *, region: _Region | None = None, fields: Sequence[str] | None = None) -> Any:
    """Read a pinned result or discovery hit, optionally slicing an external grid or array.

    Parameters
    ----------
    db : Database
        Open database owning the pinned result and its storage codec.
    ref : SavedResultRef or discovery hit
        Specific saved version, optionally selecting a nested product.
    region : tuple of slice, optional
        Forward slices in stored axis order.
    fields : Sequence[str] | None, optional
        Dataset names to read from a grid.

    Returns
    -------
    object
        Decoded scientific product, retaining units and axis order for grid
        slices.

    See Also
    --------
    HDF5Storage : Configure external reads and checksum verification.

    Notes
    -----
    Without a selection the owning database resolves the saved value. Partial reads
    require an external product and HDF5Storage. A discovery hit can address just
    one output of a pipeline.

    Examples
    --------
    Use an open database db and a saved Cartesian volume ref containing the field
    values.

    >>> from pynbodyext import viz
    >>> restored = viz.load(db, ref)
    >>> assert restored["values"].ndim == 3
    """
    path = getattr(ref, "output_path", ())
    if hasattr(ref, "output_path"):
        ref = ref.ref
    partial = region is not None or fields is not None
    if not path and not partial:
        return db.fetch(ref).value
    # Resolve descriptors from the pinned version in this Database. The
    # caller may have changed the display metadata returned by discovery.
    summary = db.describe(ref)
    if path:
        outputs = {tuple(item["output"]): item for item in summary.get("viz_outputs", ())}
        metadata = outputs[path]
        if not partial and "external" not in metadata:
            value = db.fetch(ref).value
            for name in path:
                value = value[name]
            return value
    else:
        metadata = summary.get("viz", {})
    if not isinstance(db.codec, HDF5Storage) or "external" not in metadata:
        raise ValueError("Partial reads require an external product and an HDF5Storage codec.")
    return db.codec.read(ExternalFileRef._from_payload(metadata["external"]), region=region, fields=fields)
