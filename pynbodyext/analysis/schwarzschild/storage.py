"""Portable measurement metadata and bounded access to optional orbit block files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

from pynbodyext.calculate.store.codec import ValueCodec
from pynbodyext.products import orbit_blocks

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from pynbodyext.products.orbit_blocks import Block


def signature(*values: Any) -> str:
    """Hash portable inputs including units, dtype, order and the algorithm revision."""
    return ValueCodec(portable_only=True).content_hash(("schwarzschild-v1", *values))


def _header(record: Any) -> bytes:
    meta = type(record)({k: v for k, v in record.items() if k not in ("blocks", "archive")})
    data = ValueCodec(portable_only=True, compress_arrays=True).encode(meta)
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def store_blocks(record: Any, blocks: Iterable[Block], path: str | Path | None) -> None:
    """Finish a reduction in memory or store its output incrementally."""
    if path is None:
        record["blocks"] = tuple((rows.stop, arrays) for rows, arrays in blocks)
    else:
        file = Path(path).resolve()
        key = orbit_blocks.write(file, blocks, record["n_columns"], lambda: _header(record))
        record["archive"] = (str(file), key)


def iter_blocks(record: Any, fields: set[str] | None = None) -> Iterator[Block]:
    """Read all or just selected arrays from consecutive column blocks."""
    if "archive" in record:
        file, key = record["archive"]
        yield from orbit_blocks.read_blocks(file, key, record["n_columns"], fields=fields)
        return
    start = 0
    for stop, arrays in record.get("blocks", ()):
        if not start < stop <= record["n_columns"]:
            raise ValueError("Invalid orbit block order.")
        yield slice(start, stop), arrays if fields is None else {k: arrays[k] for k in fields}
        start = stop
    if start != record.get("n_columns", 0):
        raise ValueError("Incomplete orbit record.")


class OrbitStorage:
    """Shared file methods for detached orbit measurements."""

    def save(self, path: str | Path) -> None:
        """Write a new self-contained HDF5 product, streaming external blocks."""
        data: Any = self
        orbit_blocks.write(path, iter_blocks(self), data.get("n_columns", 0), lambda: _header(self))

    @classmethod
    def load(cls, path: str | Path, *, lazy: bool = False) -> Self:
        """Read a saved measurement, optionally streaming large columns from the original file."""
        file = Path(path).resolve()
        header, key, size = orbit_blocks.read_header(file)
        record = ValueCodec(portable_only=True).decode(json.loads(header))
        if record.get("n_columns", 0) != size or type(record) is not cls:
            raise ValueError(f"Expected a complete {cls.__name__} archive.")
        data: Any = record
        if size:
            if lazy:
                data["archive"] = (str(file), key)
            else:
                store_blocks(record, orbit_blocks.read_blocks(file, key, size), None)
        return record
