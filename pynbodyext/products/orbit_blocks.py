"""Versioned, sequential HDF5 blocks for orbit samples and sparse numerical columns."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from pathlib import Path

Block = tuple[slice, dict[str, np.ndarray]]
_FORMAT = "pynbodyext.orbit-blocks.v1"


def write(path: str | Path, blocks: Iterable[Block], size: int, header: Callable[[], bytes]) -> str:
    """Create a new file and mark it complete only after consuming all columns and metadata."""
    import h5py

    key = uuid4().hex
    with h5py.File(path, "x") as f:
        f.attrs["format"] = _FORMAT
        f.attrs["key"] = key
        group = f.create_group("blocks")
        offset = 0
        for rows, arrays in blocks:
            if rows.start != offset or rows.step is not None or not offset < rows.stop <= size or not arrays:
                raise ValueError("Orbit blocks must cover consecutive columns.")
            node = group.create_group(str(len(group)))
            node.attrs["stop"] = offset = rows.stop
            for name, array in arrays.items():
                if not name.isidentifier() or array.dtype.kind not in "iufb" or not array.ndim:
                    raise ValueError("Expected named numeric orbit arrays.")
                node.create_dataset(name, data=array, chunks=True, fletcher32=True)
        if offset != size:
            raise ValueError("Incomplete orbit blocks.")
        f.create_dataset("metadata", data=np.frombuffer(header(), dtype=np.uint8), chunks=True, fletcher32=True)
        f.attrs["columns"] = size
        f.flush()
        f.attrs["complete"] = True
    return key


def read_header(path: str | Path) -> tuple[bytes, str, int]:
    """Read only the portable record header, leaving all phase and matrix blocks on disk."""
    import h5py

    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != _FORMAT or not f.attrs.get("complete", False):
            raise ValueError("Unknown or incomplete orbit archive.")
        return f["metadata"][...].tobytes(), str(f.attrs["key"]), int(f.attrs["columns"])


def read_blocks(path: str | Path, key: str, size: int, *, fields: set[str] | None = None) -> Iterator[Block]:
    """Stream selected arrays in original orbit order, rejecting replaced or incomplete files."""
    import h5py

    with h5py.File(path, "r") as f:
        if (
            f.attrs.get("format") != _FORMAT
            or not f.attrs.get("complete", False)
            or f.attrs.get("key") != key
            or f.attrs.get("columns") != size
        ):
            raise ValueError("Orbit archive was replaced or is incomplete.")
        group = f["blocks"]
        offset = 0
        for i in range(len(group)):
            node = group[str(i)]
            end = int(node.attrs["stop"])
            if not offset < end <= size:
                raise ValueError("Invalid orbit column range.")
            names = node.keys() if fields is None else fields
            yield slice(offset, end), {name: node[name][...] for name in names}
            offset = end
        if offset != size:
            raise ValueError("Incomplete orbit blocks.")
