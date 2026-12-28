"""Particle-free snapshots of measured fields on one shared bin grid."""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nsmallest
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.display import compact_repr
from pynbodyext.calculate.interfaces import _register_builtin_factory
from pynbodyext.calculate.nodes.post import BoundPost, Post
from pynbodyext.calculate.store.codec import BinValue, ValueCodec
from pynbodyext.util.arrays import grid_context, unit_label_for_storage

from ._adapters.fields import grid_profiles_type
from ._adapters.query_metadata import canonical_density, unique_label
from .arrays import BinsArray, Field1D, _FieldT
from .axes import BinAxis, BinAxisAccessor
from .columns import ColumnKey, PerBin, column_name, is_projection, measured_column, projection
from .extensions import BinQuery, density_base, query_name, same_key
from .grid_operations import GridOperations
from .plot import BinPlotMixin
from .registries import DEFAULT_REGISTRY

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
            "readonly": not array.flags.writeable,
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
        self._sources: dict[str, str] = {}
        for key, item in fields.items():
            # Density shorthands and manual aliases may retain the source name.
            # A numeric suffix identifies a collision between recorded labels.
            name = item["name"]
            if (
                isinstance(name, str)
                and key.startswith(f"{name}#")
                and key[len(name) + 1 :].isdecimal()
                and name in fields
                and item["field"]
                and fields[name]["field"]
                and name == fields[name]["name"]
            ):
                raise ValueError(f"Ambiguous saved field {name!r}. Recompute with distinct names.")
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

            if item.get("readonly", False):
                self._fields[key].flags.writeable = False
            self._index_source(key, self._fields[key])

    def _index_source(self, key: str, field: BinsArray) -> None:
        metadata = field.provenance
        source = metadata.get("selected_source")
        if isinstance(source, str):
            self._sources.setdefault(source, key)
        marker = metadata.get("per_bin")
        if marker is not None and is_projection(marker):
            self._sources.setdefault(column_name(marker), key)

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

    def select(self, *keys: ColumnKey, **named: ColumnKey) -> SavedBins[_FieldT]:
        """Return just these previously measured columns on a shared offline grid."""
        return detach_columns(self, keys, named)

    def keys(self) -> list[str]:
        """List the stored field names in sorted order."""
        return sorted(self._fields)

    def __repr__(self) -> str:
        axes = compact_repr(tuple(axis.alias for axis in self.axes), max_length=48)
        names = nsmallest(3, self._fields)
        hidden = len(self._fields) - len(names)
        more = f" +{hidden}" if hidden else ""
        return (
            f"{type(self).__name__}(shape={self.shape_bins}, axes={axes}, "
            f"fields={compact_repr(names, max_length=60)}{more}, nsubs={len(self.subsets)})"
        )

    def __getitem__(self, key: ColumnKey) -> _FieldT:
        """Read a saved column by name or validate a typed query against its saved definition."""
        query = key
        marker = None
        if isinstance(query, (str, BinQuery)):
            label = query_name(query)
        else:
            _, marker = projection(query)
            label = column_name(marker)
        label = self._sources.get(label, label)
        if label in self._fields:
            column = self._fields[label]
            if marker is not None and not same_key(marker, column.provenance.get("per_bin")):
                raise KeyError("Saved calculator column has different settings.")
            if isinstance(query, BinQuery):
                recipe = column.provenance.get("bin_query")
                if not recipe or not same_key(recipe[1:4], (query.name, query.version, query.params)):
                    raise KeyError(f"Saved definition for {key!r} does not match the requested version or parameters")
            return cast("_FieldT", column)
        base = density_base(query) if isinstance(query, str) else None
        if base is not None:
            canonical = canonical_density(base)
            canonical = self._sources.get(canonical, canonical)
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


def _detach(grid: Any, fields: dict[str, BinsArray], sources: dict[str, str] | None = None) -> SavedBins[Any]:
    """Copy geometry once and restrict downstream access to the requested columns."""
    if not fields:
        raise ValueError("Select at least one bin field.")
    axes = BinAxisAccessor(tuple(_axis(_axis_payload(axis)) for axis in grid.axes))
    detached: SavedBins[Any] = SavedBins(axes, {})
    detached.conversion_context = grid_context(grid)
    for key, field in fields.items():
        if field.bins is not grid:
            raise ValueError("All columns must come from the same grid.")
        values = SimArray(np.asarray(field), field.units, copy=False)
        metadata = field.provenance
        if sources and sources[key] != key:
            metadata.setdefault("selected_source", sources[key])
        result = BinsArray(detached, values, name=field.name, field=field.field, mode=field.mode, provenance=metadata)
        result.flags.writeable = False
        detached._fields[key] = result
        detached._index_source(key, result)
    return detached


def detach_field(field: _FieldT) -> _FieldT:
    """Expose just this measurement to downstream nodes without particle references."""
    key = field.name or "field"
    return cast("_FieldT", _detach(field.bins, {key: field})[key])


def _selection(items: tuple[ColumnKey, ...], named: dict[str, ColumnKey]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not items:
        raise ValueError("Select at least one bin field.")
    names = tuple(query_name(k) if isinstance(k, (str, BinQuery)) else column_name(projection(k)[1]) for k in items)
    labels = (*names[: len(items) - len(named)], *named)
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate column label. Assign distinct output names.")
    for alias, name in zip(named, names[len(items) - len(named) :], strict=True):
        if not alias.isidentifier():
            raise ValueError("Column aliases must be nonempty identifiers.")
        if alias != name and (alias in names or DEFAULT_REGISTRY.definition(alias) is not None):
            raise ValueError(f"Alias {alias!r} would hide a scientific column.")
    return labels, names


def detach_columns(grid: Any, keys: Iterable[ColumnKey], named: dict[str, ColumnKey] | None = None) -> SavedBins[Any]:
    named = named or {}
    items = (*keys, *named.values())
    labels, names = _selection(items, named)
    columns = {}
    for label, key in zip(labels, items, strict=True):
        if isinstance(grid, SavedBins) or isinstance(key, (str, BinQuery)):
            columns[label] = grid[key]
        else:
            columns[label] = grid[key if isinstance(key, PerBin) else PerBin(key)]
    return _detach(grid, columns, dict(zip(labels, names, strict=True)))


@dataclass(frozen=True)
class AsColumns(Post[Any, SavedBins[Any]], name="bin_columns", version=2):
    """Bind versioned column requests for evaluation in the source grid's frame.

    Parameters
    ----------
    keys : tuple
        Encoded column names and queries selected on the grid.
    labels : tuple
        Ordered output labels retained alongside the original measurement identities.

    Returns
    -------
    SavedBins
        Detached columns on a shared grid after the selection runs.

    Notes
    -----
    Selection retains grid dimensions, geometry and measured units. New
    particle-dependent columns require a live grid with its original selection
    and frame. Bind all needed requests with the plan's select method.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> x, y = (Bin1D(k, edges=[0, 1, 2]) for k in "xy")
    >>> plan = (x @ y).select("count", "mass.sum")
    >>> assert plan.operation == "value.bin_columns"
    """

    keys: tuple[Any, ...]
    labels: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.keys or len(self.labels) != len(self.keys) or len(set(self.labels)) != len(self.labels):
            raise ValueError("Each selected column requires a unique label.")
        names = tuple(column_name(k) for k in self.keys)
        for label, name in zip(self.labels, names, strict=True):
            if label != name and (
                not label.isidentifier() or label in names or DEFAULT_REGISTRY.definition(label) is not None
            ):
                raise ValueError(f"Invalid or conflicting column label {label!r}.")

    def process(self, value: Any) -> SavedBins[Any]:
        """Read the premeasured columns on one shared grid, retaining their original identities."""
        items = dict(zip(self.labels, self.keys, strict=True))
        fields = {label: measured_column(value, key) for label, key in items.items()}
        return _detach(value, fields, {label: column_name(key) for label, key in items.items()})


def select_columns(
    source: Any, keys: Iterable[ColumnKey], named: dict[str, ColumnKey] | None = None
) -> BoundPost[SavedBins[Any]]:
    named = named or {}
    items = (*keys, *named.values())
    labels, _ = _selection(items, named)
    encoded = tuple(projection(k)[1] for k in items)
    return AsColumns(encoded, labels)(source._with_queries(items))


_register_builtin_factory("saved_bins", SavedBins._from_payload)
