"""Write aligned scalar fields as a single stream of Cartesian HDF5 blocks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.kernels.values import _unit_text

from ._layout import _blocks, _chunk_size, _layout, _size
from .field_products import _names
from .grid import _write_layout

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from ._layout import _Chunks, _Region


def write_field_blocks(
    file: Any,
    *,
    edges: tuple[Any, ...],
    periodic: bool,
    units: Mapping[str, Any],
    block_shape: _Chunks,
    blocks: Callable[[_Chunks], Iterable[tuple[_Region, Mapping[str, Any]]]],
) -> None:
    """Request the clipped chunk shape and commit only after verifying full xyz coverage."""
    keys = _names(tuple(units))
    geometry = {"axes": ("x", "y", "z"), "edges": edges, "periodic": periodic, "include_rightmost": (True, True, True)}
    grid = _layout(geometry, keys[0])
    for key in keys[1:]:
        _layout(geometry, key)
    size = _chunk_size(block_shape, grid.shape)
    _write_layout(file, grid, geometry)
    file.attrs["product_fields"] = keys
    datasets = {}
    for key in keys:
        ds = file.create_dataset(key, shape=grid.shape, dtype="f8", chunks=size, fletcher32=True)
        ds.attrs["units"] = _unit_text(units[key])
        datasets[key] = ds

    # Check coverage without a voxel mask. Exhausting the producer also runs
    # the final global mass checks before we mark the file complete.
    for expected, (region, values) in zip(_blocks(grid.region(None), size), blocks(size), strict=True):
        if region != expected or values.keys() != datasets.keys():
            raise ValueError("Expected all grid fields in consecutive xyz blocks.")
        shape = _size(region)
        for key, data in values.items():
            if data.shape != shape:
                raise ValueError("Grid block shape does not match its region.")
            datasets[key][region] = data
    file.attrs["complete"] = True
