"""Grid geometry and block selection shared by product I/O and spectral measurements."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from os import PathLike
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins._values import (
    _reject_masked as _reject_masked,
    _unit as _unit,
    _unit_bases as _unit_bases,
    _unit_text as _unit_text,
)
from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import increasing_edges as _boundaries, scalar_in_units as _scalar

_Path: TypeAlias = str | PathLike[str]
_Region: TypeAlias = tuple[slice, ...]
_Chunks: TypeAlias = tuple[int, ...]
_XYZ = ("x", "y", "z")
_TAGS = ("los_axis", "weight_field", "temperature_field", "method")
_PPV_SCALARS = ("atomic_mass", "systemic_velocity", "instrumental_sigma")


def _edge(name: str, values: Any) -> SimArray:
    _reject_masked(values)
    unit = "kpc" if name in _XYZ else "km s^-1" if name == "velocity" else _unit(values)
    edge = _boundaries(values.in_units(unit) if units.has_unit(values) else values, name)
    if len(edge) < 2:
        raise ValueError("An axis needs at least two edges.")
    return SimArray(edge, unit)


@dataclass(frozen=True)
class _Layout:
    field: str
    axes: tuple[str, ...]
    edges: tuple[SimArray, ...]

    @property
    def shape(self) -> _Chunks:
        return tuple(len(e) - 1 for e in self.edges)

    def region(self, region: _Region | None) -> _Region:
        if region is None:
            return tuple(slice(0, n) for n in self.shape)
        if len(region) != len(self.axes) or any(not isinstance(i, slice) or i.step not in (None, 1) for i in region):
            raise ValueError("Provide one contiguous, forward slice per axis.")
        result = tuple(slice(*i.indices(n)[:2]) for i, n in zip(region, self.shape, strict=True))
        if any(i.start >= i.stop for i in result):
            raise ValueError("Every selected axis must be nonempty.")
        return result

    def regular_steps(self) -> np.ndarray:
        steps = []
        for e in self.edges:
            dx = np.diff(np.asarray(e))
            if not np.allclose(dx, dx.mean(), rtol=1e-9, atol=0):
                raise ValueError("Linear coordinates require uniform spacing along each axis.")
            steps.append(dx.mean())
        return np.array(steps)


def _layout(result: Mapping[str, Any], field: str | None) -> _Layout:
    if field is None:
        field = result.get("product_field", "cube" if "cube" in result else "values")
    if (
        not isinstance(field, str)
        or not field.isidentifier()
        or field in _PPV_SCALARS
        or field in _TAGS
        or field in {"axes", "edges", "product_field", "periodic", "include_rightmost"}
        or field.endswith(("_axis", "_edges"))
    ):
        raise ValueError("Supply a valid scalar field name.")
    if "axes" in result:
        names = tuple(result["axes"])
        edges = tuple(result["edges"])
    else:
        names = (result["x_axis"], result["y_axis"])
        edges = (result["x_edges"], result["y_edges"])
        if field == "cube":
            names += ("velocity",)
            edges += (result["velocity_edges"],)
    if (
        not names
        or len(names) != len(edges)
        or len(names) > 4
        or any(not isinstance(x, str) or not x.isidentifier() for x in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Provide one to four distinct names with matching physical edges.")
    return _Layout(field, names, tuple(_edge(name, e) for name, e in zip(names, edges, strict=True)))


def _validate(data: Any, shape: _Chunks) -> np.ndarray:
    _reject_masked(data)
    array = np.asarray(data)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"Expected a real scalar field with shape {shape}.")
    return array


def _size(region: _Region) -> _Chunks:
    return tuple(i.stop - i.start for i in region)


def _chunk_size(chunks: _Chunks | None, shape: _Chunks) -> _Chunks:
    if chunks is None:
        side = int(2 ** (18 // len(shape)))
        chunks = (side,) * len(shape)
    if len(chunks) != len(shape):
        raise ValueError("Specify a chunk length for every axis.")
    for size in chunks:
        check_integer(size, "chunk size")
    return tuple(min(int(x), n) for x, n in zip(chunks, shape, strict=True))


def _blocks(region: _Region, chunks: _Chunks) -> Iterator[_Region]:
    starts = [range(i.start, i.stop, c) for i, c in zip(region, chunks, strict=True)]
    for origin in product(*starts):
        yield tuple(slice(k, min(k + c, i.stop)) for k, c, i in zip(origin, chunks, region, strict=True))


def _k_axis(k_edges: Any, frequency: list[np.ndarray]) -> BinAxis:
    if k_edges is None:
        dk = min((abs(k[1]) for k in frequency if len(k) > 1), default=1.0)
        kmax = np.linalg.norm([np.abs(k).max() for k in frequency])
        # A very thin dimension can place adjacent modes many millions
        # of fundamental steps apart. Bound the number of default shells.
        dk = max(dk, kmax / max(map(len, frequency)))
        edges = np.arange(int(kmax / dk) + 2) * dk
    else:
        if isinstance(k_edges, (tuple, list)):
            k_edges = [_scalar(edge, "kpc^-1", "k_edges") for edge in k_edges]
        elif units.has_unit(k_edges):
            k_edges = k_edges.in_units("kpc^-1")
        edges = _boundaries(k_edges, "k_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("Supply at least two nonnegative k_edges.")
    return BinAxis("k", "k", edges[:-1], edges[1:])
