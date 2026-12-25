"""Adapt one-dimensional bin fields to read-only columns and profile operations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pynbody.array import SimArray

from pynbodyext.util.arrays import grid_context

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.bins.extensions import BinQuery
    from pynbodyext.calculate.bins.profiles import GridProfilePlan, GridProfiles, ProfilePost
    from pynbodyext.calculate.nodes.post import Post


def query_type() -> type[BinQuery[Any]]:
    from pynbodyext.calculate.bins.extensions import BinQuery

    return BinQuery


def _detach(values: Any) -> SimArray:
    array = SimArray(np.array(values, copy=True), getattr(values, "units", None))
    array.flags.writeable = False
    return array


def detached_columns(grid: Any, columns: dict[str, Any]) -> dict[str, Any]:
    """Detach coordinates, provenance and fields from a single measured grid."""
    if grid.ndim != 1 or not columns:
        raise ValueError("A profile requires a 1-D grid with at least one column")
    if any(field.shape != grid.shape_bins or field.bins is not grid for field in columns.values()):
        raise ValueError("All columns must be scalar fields of the same 1-D grid")
    axis = grid.axes[0]
    return {
        "x": _detach(axis.centers),
        "lower": _detach(axis.mins),
        "upper": _detach(axis.maxs),
        "axis": axis.prop if isinstance(axis.prop, str) else None,
        "context": grid_context(grid),
        "columns": {key: _detach(field) for key, field in columns.items()},
        "provenance": {key: dict(field.provenance) for key, field in columns.items()},
    }


def encode_columns(keys: tuple[str | BinQuery[Any], ...]) -> tuple[Any, ...]:
    """Capture the exact dependencies while building the selection plan."""
    from pynbodyext.calculate.bins.extensions import BinQuery, encode_key

    if not keys:
        raise ValueError("Select one or more profile keys")
    if any(not isinstance(key, (str, BinQuery)) for key in keys):
        raise TypeError("Select columns using field names or bin queries.")
    return tuple(encode_key(key) for key in keys)


def select_columns(grid: Any, encoded: tuple[Any, ...]) -> dict[str, Any]:
    """Resolve selected names at execution time, within the measurement frame."""
    from pynbodyext.calculate.bins.extensions import decode_key, query_name

    keys = (decode_key(key) for key in encoded)
    return {query_name(key): grid[key] for key in keys}


def recorded_name(metadata: dict[str, Any]) -> str | None:
    """Read the registered name without consulting a live registry or snapshot."""
    from pynbodyext.calculate.bins.extensions import _TAG

    recipe = metadata.get("bin_query")
    if isinstance(recipe, (tuple, list)) and len(recipe) >= 2 and recipe[0] == _TAG and isinstance(recipe[1], str):
        return recipe[1]
    return None


class _GridPosts:
    """Discover multi-column operations without running a particle query."""

    def __init__(
        self,
        owner: GridProfiles | GridProfilePlan,
        axis: object,
        available: Callable[[], dict[str, type[Post[Any, Any]]]],
    ) -> None:
        self._available = available
        self._owner = owner
        self._axis = axis

    def _operations(self) -> dict[str, type[ProfilePost[Any]]]:
        # The supplied ProfilePost.available already filters by class.
        return cast("dict[str, type[ProfilePost[Any]]]", self._available())

    def __dir__(self) -> list[str]:
        return sorted(
            name for name, cls in self._operations().items() if cls._columns and cls.supports_axis(self._axis)
        )

    def __getattr__(self, name: str) -> Any:
        cls = self._operations().get(name)
        if cls is None or not cls._columns or not cls.supports_axis(self._axis):
            raise AttributeError(name)

        def call(**settings: Any) -> Any:
            return self._owner.apply(cls(**settings))

        return call
