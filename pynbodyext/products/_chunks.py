"""Aligned columns and slices for in-memory and file-backed particle chunks."""

from collections.abc import Iterable, Iterator, Mapping
from typing import Any, TypeAlias

from pynbodyext.util._particle_fields import check_field_names

_Chunk: TypeAlias = Mapping[str, Any]


_DEFAULT_SIZE = 65536


def _names(fields: Iterable[str]) -> tuple[str, ...]:
    if isinstance(fields, str):
        raise ValueError("Supply a sequence of field names.")
    names = tuple(fields)
    check_field_names(*names)
    if len(set(names)) != len(names):
        raise ValueError("Use distinct field names.")
    return names


def _slices(n: int, chunk_size: int) -> Iterator[slice]:
    # Preserve unit and component information for an empty selection.
    for start in range(0, max(1, n), chunk_size):
        yield slice(start, min(n, start + chunk_size))
