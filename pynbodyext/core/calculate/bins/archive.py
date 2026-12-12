"""Particle-free snapshots of measured fields on one shared bin grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.core.calculate.interfaces import register_node_factory
from pynbodyext.core.calculate.store.codec import BinValue, ValueCodec

from ._query_cache import unique_label
from ._query_engines import DensityResolver
from .arrays import BinsArray
from .axes import BinAxis, BinAxisAccessor
from .plot import BinPlotMixin

if TYPE_CHECKING:
    from collections.abc import Iterable

# A grid never needs an opaque object, even inside a local (pickle-enabled) store.
_CODEC = ValueCodec(portable_only=True, compress_arrays=True)


def _axis_payload(axis: BinAxis) -> dict[str, Any]:
    return {
        "alias": axis.alias,
        "prop": axis.prop if isinstance(axis.prop, str) else None,
        "edges": _CODEC.encode(axis.edges),
        "units": str(axis.units) if axis.units is not None else None,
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
            "data": _CODEC.encode(array),
            "name": array.name,
            "field": array.field,
            "mode": array.mode,
            "provenance": _CODEC.encode(array.provenance),
        }
        for key, array in fields.items()
    }


def encode_bins(
    axes: BinAxisAccessor, fields: dict[str, BinsArray], subsets: Iterable[tuple[str, dict[str, BinsArray]]]
) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for label, values in subsets:
        if values:
            groups[unique_label(label, groups)] = _fields(values)
    return {"axes": [_axis_payload(axis) for axis in axes], "fields": _fields(fields), "subsets": groups}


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


class SavedBins(BinPlotMixin, BinValue):
    """One version of a grid. Only previously measured fields can be read."""

    def __init__(self, axes: BinAxisAccessor, fields: dict[str, Any]) -> None:
        self.axes = axes
        self.shape_bins = tuple(axis.nbins for axis in axes)
        self.ndim = len(axes)
        self.subsets: dict[str, SavedBins] = {}
        self._fields: dict[str, BinsArray] = {}
        for key, item in fields.items():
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
        return grid

    def _bin_payload(self) -> dict[str, Any]:
        return encode_bins(self.axes, self._fields, ((k, v._fields) for k, v in self.subsets.items()))

    def keys(self) -> list[str]:
        return sorted(self._fields)

    def __getitem__(self, key: str) -> BinsArray:
        if key in self._fields:
            return self._fields[key]
        base = DensityResolver.strip(key)
        if base is not None:
            canonical = DensityResolver.canonical(base)
            if canonical in self._fields:
                return self._fields[canonical]
        raise KeyError(f"{key!r} was not saved in this version. Available fields: {self.keys()}")

    @property
    def _axis(self) -> BinAxis:
        if self.ndim != 1:
            raise ValueError("select an axis with .axes[name] for a multidimensional grid")
        return self.axes[0]

    @property
    def centers(self) -> np.ndarray:
        return self._axis.centers

    @property
    def edges(self) -> np.ndarray:
        return self._axis.edges


register_node_factory("saved_bins", SavedBins._from_payload)
