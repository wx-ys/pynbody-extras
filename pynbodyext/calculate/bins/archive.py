"""Particle-free snapshots of measured fields on one shared bin grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.interfaces import _register_builtin_factory
from pynbodyext.calculate.nodes.post import BoundPost, Post
from pynbodyext.calculate.store.codec import BinValue, ValueCodec
from pynbodyext.util.arrays import grid_context, unit_label_for_storage

from ._adapters.fields import grid_profiles_type
from ._query_cache import unique_label
from ._query_engines import DensityResolver
from .arrays import BinsArray, Field1D, _FieldT
from .axes import BinAxis, BinAxisAccessor
from .extensions import BinQuery, decode_key, encode_key, query_name, same_key
from .grid_operations import GridOperations
from .plot import BinPlotMixin

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .profiles import GridProfiles
else:
    from typing import ForwardRef

    GridProfiles = ForwardRef("grid_profiles_type()")

# A grid never needs an opaque object, even inside a local (pickle-enabled) store.
_CODEC = ValueCodec(portable_only=True, compress_arrays=True)


def _axis_payload(axis: BinAxis) -> dict[str, Any]:
    return {
        "alias": axis.alias,
        "prop": axis.prop if isinstance(axis.prop, str) else None,
        "edges": _CODEC.encode(axis.edges),
        "units": unit_label_for_storage(axis.units),
        "include_rightmost": axis.include_rightmost,
    }


def _axis(data: dict[str, Any]) -> BinAxis:
    edges = _CODEC.decode(data["edges"])
    if edges.ndim == 1:
        mins, maxs = edges[:-1], edges[1:]
    elif edges.ndim == 2 and edges.shape[1] == 2:
        mins, maxs = edges[:, 0], edges[:, 1]
    else:
        raise ValueError("invalid stored bin edges")
    return BinAxis(data["alias"], data["prop"], mins, maxs, data["include_rightmost"], data["units"])


def _fields(fields: dict[str, BinsArray]) -> dict[str, Any]:
    return {
        key: {
            "data": _CODEC.encode(array.view(SimArray)),
            "name": array.name,
            "field": array.field,
            "mode": array.mode,
            "provenance": _CODEC.encode(array.provenance),
        }
        for key, array in fields.items()
    }


def encode_bins(
    axes: BinAxisAccessor,
    fields: dict[str, BinsArray],
    subsets: Iterable[tuple[str, dict[str, BinsArray]]],
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for label, values in subsets:
        if values:
            groups[unique_label(label, groups)] = _fields(values)
    payload = {"axes": [_axis_payload(axis) for axis in axes], "fields": _fields(fields), "subsets": groups}
    if context:
        payload["context"] = {k: float(v) for k, v in context.items() if k in ("a", "h")}
    return payload


def _encode_field(field: BinsArray) -> dict[str, Any]:
    grid = field.bins
    return encode_bins(grid.axes, {"field": field}, (), grid_context(grid))


_register_builtin_factory("encode_field", _encode_field)


def bin_summaries(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Project grid metadata at write time without copying array bytes."""

    def units(fields: dict[str, Any]) -> dict[str, str | None]:
        return {key: item["data"].get("units") for key, item in fields.items()}

    summaries = []
    for path, node in _CODEC.bin_outputs(payload):
        axes = []
        for axis in node["axes"]:
            edges = axis["edges"]
            shape = edges["shape"]
            axes.append(
                {
                    "alias": axis["alias"],
                    "bins": shape[0] - 1 if len(shape) == 1 else shape[0],
                    "units": edges.get("units", axis["units"]),
                }
            )
        summaries.append(
            {
                "output": list(path),
                "axes": axes,
                "fields": units(node["fields"]),
                "subsets": {name: units(fields) for name, fields in node["subsets"].items()},
            }
        )
    return summaries


class SavedBins(BinPlotMixin, BinValue, GridOperations[_FieldT]):
    """A detached grid containing only the measured fields retained at save time.

    Attributes
    ----------
    axes : BinAxisAccessor
        Materialized geometry in bin order.
    shape_bins : tuple of int
        One interval count for each axis.
    ndim : int
        Number of axes.
    subsets : dict
        Named subgrids retained with their own measured columns.
    conversion_context : dict
        Available scale factor and Hubble conversion factors for physical units.

    See Also
    --------
    BinNDResult : Query additional particle fields while the snapshot is available.

    Notes
    -----
    Use select on a live grid or load a stored result. The archive contains no
    underlying snapshot or particle membership. Requesting a missing field raises
    KeyError. Use keys() to inspect the available measurements before running
    offline operations.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import SavedBins, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> archive = grid.select("count", "mass.sum")
    >>> assert isinstance(archive, SavedBins)
    >>> assert set(archive.keys()) == {"count", "mass.sum"}
    >>> np.testing.assert_allclose(archive["mass.sum"].in_units("Msol"), [4, 5])
    """

    def __init__(self, axes: BinAxisAccessor, fields: dict[str, Any]) -> None:
        self.axes = axes
        self.conversion_context: dict[str, float] = {}
        self.shape_bins = tuple(axis.nbins for axis in axes)
        self.ndim = len(axes)
        self.subsets: dict[str, SavedBins] = {}
        self._fields: dict[str, BinsArray] = {}
        self._ambiguous: set[str] = set()
        for key, item in fields.items():
            # Older grids could write two pipelines under the same label,
            # assigning #2 by insertion order. Apply results have no field.
            name = item["name"]
            if (
                name != key
                and name in fields
                and item["field"]
                and fields[name]["field"]
                and name == fields[name]["name"]
            ):
                self._ambiguous.add(name)
            values = _CODEC.decode(item["data"])
            if not isinstance(values, np.ndarray) or values.shape[: self.ndim] != self.shape_bins:
                raise ValueError(f"stored field {key!r} does not match bin grid {self.shape_bins}")
            self._fields[key] = BinsArray(
                self,
                values,
                name=item["name"],
                field=item["field"],
                mode=item["mode"],
                provenance=_CODEC.decode(item["provenance"]),
            )

    @classmethod
    def _from_payload(cls, data: dict[str, Any]) -> SavedBins:
        axes = BinAxisAccessor(tuple(_axis(axis) for axis in data["axes"]))
        if not len(axes):
            raise ValueError("a saved grid requires at least one axis")
        grid = cls(axes, data["fields"])
        grid.subsets = {name: cls(axes, fields) for name, fields in data["subsets"].items()}
        grid.conversion_context = dict(data.get("context", {}))
        for subset in grid.subsets.values():
            subset.conversion_context = grid.conversion_context
        return grid

    def _bin_payload(self) -> dict[str, Any]:
        return encode_bins(
            self.axes, self._fields, ((k, v._fields) for k, v in self.subsets.items()), self.conversion_context
        )

    @property
    def profile(self: SavedBins[Field1D]) -> GridProfiles:
        """Access profile operations on the saved one-dimensional grid."""
        return grid_profiles_type()(self)

    def select(self, *keys: str | BinQuery[Any]) -> SavedBins[_FieldT]:
        """Return just these previously measured columns on a shared offline grid."""
        return detach_columns(self, keys)

    def keys(self) -> list[str]:
        """List the stored field names in sorted order."""
        return sorted(self._fields)

    def __getitem__(self, key: str | BinQuery[Any]) -> _FieldT:
        """Read a saved column by name or validate a typed query against its saved definition."""
        query = key
        key = query_name(query)
        if key in self._ambiguous:
            raise KeyError(f"Ambiguous saved field {key!r}. Recompute the measurements with distinct names.")
        if key in self._fields:
            column = self._fields[key]
            if isinstance(query, BinQuery):
                recipe = column.provenance.get("bin_query")
                if not recipe or not same_key(recipe[1:4], (query.name, query.version, query.params)):
                    raise KeyError(f"Saved definition for {key!r} does not match the requested version or parameters")
            return cast("_FieldT", column)
        base = DensityResolver.strip(key)
        if base is not None:
            canonical = DensityResolver.canonical(base)
            if canonical in self._fields:
                return cast("_FieldT", self._fields[canonical])
        raise KeyError(f"{key!r} was not saved in this version. Available fields: {self.keys()}")

    @property
    def _axis(self) -> BinAxis:
        if self.ndim != 1:
            raise ValueError("select an axis with .axes[name] for a multidimensional grid")
        return self.axes[0]

    @property
    def centers(self) -> np.ndarray:
        """Return the bin centres of a one-dimensional saved grid."""
        return self._axis.centers

    @property
    def edges(self) -> np.ndarray:
        """Return the edges or paired bounds of a one-dimensional saved grid."""
        return self._axis.edges


def _detach(grid: Any, fields: dict[str, BinsArray]) -> SavedBins[Any]:
    """Copy geometry once and restrict downstream access to the requested columns."""
    if not fields:
        raise ValueError("Select at least one bin field.")
    axes = BinAxisAccessor(tuple(_axis(_axis_payload(axis)) for axis in grid.axes))
    detached: SavedBins[Any] = SavedBins(axes, {})
    detached.conversion_context = grid_context(grid)
    for key, field in fields.items():
        if field.bins is not grid:
            raise ValueError("All columns must come from the same grid.")
        values = SimArray(np.array(field, copy=True), field.units)
        result = BinsArray(
            detached, values, name=field.name, field=field.field, mode=field.mode, provenance=field.provenance
        )
        result.flags.writeable = False
        detached._fields[key] = result
    return detached


def detach_field(field: _FieldT) -> _FieldT:
    """Expose just this measurement to downstream nodes without particle references."""
    key = field.name or "field"
    return cast("_FieldT", _detach(field.bins, {key: field})[key])


def detach_columns(grid: Any, keys: Iterable[str | BinQuery[Any]]) -> SavedBins[Any]:
    columns = {}
    for key in keys:
        if not isinstance(key, (str, BinQuery)):
            raise TypeError("Select columns using field names or bin queries.")
        columns[query_name(key)] = grid[key]
    return _detach(grid, columns)


@dataclass(frozen=True)
class AsColumns(Post[Any, SavedBins[Any]], name="bin_columns"):
    """Bind versioned column identities. The source materializes them in its frame."""

    keys: tuple[Any, ...]

    def process(self, value: Any) -> SavedBins[Any]:
        """Decode the requested queries and detach their columns on one shared grid."""
        return detach_columns(value, (decode_key(key) for key in self.keys))


def select_columns(source: Any, keys: Iterable[str | BinQuery[Any]]) -> BoundPost[SavedBins[Any]]:
    items = tuple(keys)
    if not items:
        raise ValueError("Select at least one bin field.")
    if any(not isinstance(key, (str, BinQuery)) for key in items):
        raise TypeError("Select columns using field names or bin queries.")
    return AsColumns(tuple(encode_key(key) for key in items))(source._with_queries(items))


_register_builtin_factory("saved_bins", SavedBins._from_payload)
