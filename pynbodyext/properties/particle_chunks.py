"""Stream fixed-bin particle statistics without retaining a global membership table."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from os import PathLike
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, Param, PropertyBase
from pynbodyext.calculate.params.fields import record_init_value

from ._gas import _boundaries
from ._neighbourhood import check_integer
from .columns import _scalar
from .fields import _physical_unit
from .products import _reject_masked, _unit
from .star_formation import _check_names

__all__ = ["ChunkedProfile", "chunked_profile", "iter_particle_chunks", "iter_hdf5_particles"]

_Chunk: TypeAlias = Mapping[str, Any]
_Path: TypeAlias = str | PathLike[str]
_Axes: TypeAlias = tuple[tuple[str, tuple[Any, ...]], ...]
_DEFAULT_SIZE = 65536


def _names(fields: Iterable[str]) -> tuple[str, ...]:
    if isinstance(fields, str):
        raise ValueError("Supply a sequence of field names.")
    names = tuple(fields)
    _check_names(*names)
    if len(set(names)) != len(names):
        raise ValueError("Use distinct field names.")
    return names


def _slices(n: int, chunk_size: int) -> Iterator[slice]:
    # Preserve unit and component information for an empty selection.
    for start in range(0, max(1, n), chunk_size):
        yield slice(start, min(n, start + chunk_size))


def iter_particle_chunks(
    source: SimSnap | _Chunk, fields: Iterable[str], *, chunk_size: int = _DEFAULT_SIZE
) -> Iterator[_Chunk]:
    """Yield aligned rows of the requested columns in selection order.

    Accept a snapshot, a selection, or a mapping of sliceable columns.
    Memory for the reductions scales with block size and bin count. Pynbody
    may still load a whole source field or derive a global quantity. Use
    iter_hdf5_particles when reads themselves must be bounded.
    """
    check_integer(chunk_size, "chunk_size")
    names = _names(fields)
    if not names:
        raise ValueError("Request at least one field.")
    if isinstance(source, SimSnap):
        for part in _slices(len(source), chunk_size):
            view = source[part]
            yield {key: view[key] for key in names}
    else:
        n = len(source[names[0]])
        if any(len(source[key]) != n for key in names):
            raise ValueError("Particle columns must have equal lengths.")
        for part in _slices(n, chunk_size):
            yield {key: source[key][part] for key in names}


def _dataset(file: Any, spec: str | tuple[str, int]) -> tuple[Any, int | None]:
    if isinstance(spec, str):
        ds, component = file[spec], None
    else:
        path, component = spec
        check_integer(component, "component", minimum=0)
        ds = file[path]
        if ds.ndim != 2 or component >= ds.shape[1]:
            raise ValueError("Provide a valid component of a two-dimensional dataset.")
    if ds.ndim not in (1, 2) or ds.dtype.kind not in "iuf":
        raise ValueError("Supply real scalar or vector datasets.")
    return ds, component


def iter_hdf5_particles(
    paths: _Path | Iterable[_Path],
    datasets: Mapping[str, str | tuple[str, int]],
    *,
    field_units: Mapping[str, Any],
    chunk_size: int = _DEFAULT_SIZE,
    conversion_context: Mapping[str, float] | None = None,
) -> Iterator[_Chunk]:
    """Read only the requested datasets, sequentially from each HDF5 shard.

    Map public names to dataset paths or (path, zero-based component)
    pairs. Explicitly specify every raw unit, including '1' for a pure
    number. For cosmological units pass the common scale factors (a, h)
    of this snapshot. A shard must have matching row counts. No joins,
    derived fields, mass-table substitutions or source sorting are done.
    """
    import h5py

    check_integer(chunk_size, "chunk_size")
    if not datasets or field_units.keys() != datasets.keys():
        raise ValueError("Provide a unit for every requested dataset.")
    names = _names(datasets)
    conversion = {}
    for name in names:
        unit = units.Unit(field_units[name])
        target = _physical_unit(unit)
        conversion[name] = target, unit.ratio(target, **(conversion_context or {}))
    files = (paths,) if isinstance(paths, (str, PathLike)) else paths
    for path in files:
        with h5py.File(path, "r") as file:
            columns = {name: _dataset(file, datasets[name]) for name in names}
            n = len(columns[names[0]][0])
            if any(len(ds) != n for ds, _ in columns.values()):
                raise ValueError("Shard datasets must have equal row counts.")
            for part in _slices(n, chunk_size):
                chunk = {}
                for name, (ds, component) in columns.items():
                    raw = ds[part] if component is None else ds[part, component]
                    unit, scale = conversion[name]
                    values = raw if scale == 1 else np.multiply(raw, scale, dtype=float)
                    chunk[name] = SimArray(values, unit, copy=False)
                yield chunk


def _specs(axes: Any) -> _Axes:
    pairs = tuple(axes.items()) if isinstance(axes, Mapping) else tuple(axes)
    if not pairs:
        raise ValueError("At least one fixed axis is required.")
    _names(k for k, _ in pairs)
    result = []
    for key, edges in pairs:
        _reject_masked(edges)
        if isinstance(edges, str) or len(edges) < 2:
            raise ValueError("Each axis needs at least two fixed edges.")
        # Preserve order in recipe hashes and retain large numeric edge
        # arrays by value so they are replayable without the source array.
        frozen = tuple(SimArray(float(x), edges.units) for x in edges) if units.has_unit(edges) else tuple(edges)
        result.append((key, frozen))
    return tuple(result)


def _axis(key: str, edges: tuple[Any, ...], unit: Any, include: bool) -> BinAxis:
    bounds = _boundaries([_scalar(x, unit, key) for x in edges], key)
    return BinAxis(key, key, bounds[:-1], bounds[1:], include_rightmost=include, units=unit)


def _column(chunk: _Chunk, name: str, unit: Any, *, borrow_single: bool) -> np.ndarray:
    raw = chunk[name]
    _reject_masked(raw)
    arr = np.asarray(raw)
    if arr.ndim not in (1, 2) or (arr.ndim == 2 and not arr.shape[1]) or arr.dtype.kind not in "iuf":
        raise ValueError(f"Provide a real scalar or vector per row for {name}.")
    context = raw.conversion_context() if hasattr(raw, "conversion_context") else {}
    scale = _unit(raw).ratio(unit, **context)
    if scale != 1:
        return np.multiply(arr, scale, dtype=float)
    if borrow_single and arr.dtype == np.float32:
        return arr
    return np.asarray(arr, dtype=float)


def _groups(data: Mapping[str, np.ndarray], axes: tuple[BinAxis, ...]) -> tuple[np.ndarray, np.ndarray]:
    n = len(data[axes[0].alias])
    if any(len(col) != n for col in data.values()):
        raise ValueError("Particle columns must have equal lengths.")
    valid = np.ones(n, dtype=bool)
    indices = []
    for axis in axes:
        idx, keep = axis.assign(data[axis.alias])
        indices.append(idx)
        valid &= keep
    group = np.ravel_multi_index(tuple(idx[valid] for idx in indices), tuple(ax.nbins for ax in axes))
    return valid, group


class _Moments:
    """Merge centered block moments while retaining the larger group's origin."""

    def __init__(self, n: int, tail: tuple[int, ...]) -> None:
        self.origin = np.zeros((n, *tail))
        self.mean = np.zeros_like(self.origin)
        self.m2 = np.zeros_like(self.origin)
        self.total = np.zeros_like(self.origin)
        self.weighted = np.zeros_like(self.origin)

    def add(
        self, values: np.ndarray, group: np.ndarray, weights: np.ndarray, weight: np.ndarray, old: np.ndarray
    ) -> None:
        if self.origin.shape[1:] != values.shape[1:] or not np.isfinite(values).all():
            raise ValueError("Require aligned finite field values with fixed component counts.")
        np.add.at(self.total, group, values)
        positive = weights > 0
        ids = group[positive]
        x = values[positive]
        w = weights[positive]
        if x.ndim == 2:
            w = w[:, None]
            weight, old = weight[:, None], old[:, None]
        np.add.at(self.weighted, ids, x * w)

        # Anchor near a high-weight member so a distant, negligible
        # outlier cannot erase the differences among the other rows.
        maximum = np.zeros(len(weight))
        np.maximum.at(maximum, ids, w.ravel())
        anchor = w.ravel() == maximum[ids]
        origin = self.origin.copy()
        origin[ids[anchor]] = x[anchor]
        centered = x - origin[ids]
        block = np.zeros_like(self.mean)
        np.add.at(block, ids, centered * w)
        np.divide(block, weight, out=block, where=weight > 0)
        np.add.at(self.m2, ids, w * (centered - block[ids]) ** 2)
        delta = (origin - self.origin) + (block - self.mean)
        larger = weight > old
        larger_weight = np.maximum(old, weight)
        fraction = np.divide(np.minimum(old, weight), old + weight, out=np.zeros_like(weight), where=weight > 0)
        self.m2 += (delta * np.sqrt(larger_weight * fraction)) ** 2
        # Later native blocks hold references to these same accumulators.
        self.mean[...] = np.where(larger, block - delta * fraction, self.mean + delta * fraction)
        np.copyto(self.origin, origin, where=larger)

    def result(self, shape: tuple[int, ...], weight: np.ndarray, unit: Any, wunit: Any) -> dict[str, SimArray]:
        dims = (*shape, *self.mean.shape[1:])
        if self.mean.ndim == 2:
            weight = weight[:, None]
        variance = np.divide(self.m2, weight, out=np.full_like(self.m2, np.nan), where=weight > 0)
        return {
            "sum": SimArray(self.total.reshape(dims), unit, copy=False),
            "weighted_sum": SimArray(self.weighted.reshape(dims), unit * wunit, copy=False),
            "mean": SimArray(np.where(weight > 0, self.origin + self.mean, np.nan).reshape(dims), unit, copy=False),
            "m2": SimArray(self.m2.reshape(dims), unit**2 * wunit, copy=False),
            "variance": SimArray(variance.reshape(dims), unit**2, copy=False),
            "std": SimArray(np.sqrt(variance).reshape(dims), unit, copy=False),
        }


def _native_moments() -> Callable[..., None] | None:
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, "chunk_moments", None)


def _add_numpy(
    data: dict[str, np.ndarray],
    bins: tuple[BinAxis, ...],
    weight_field: str | None,
    count: np.ndarray,
    weight: np.ndarray,
    moments: dict[str, _Moments],
) -> None:
    valid, group = _groups(data, bins)
    count += np.bincount(group, minlength=len(count))
    w = data[weight_field][valid] if weight_field is not None else np.ones(len(group))
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Weights must be finite nonnegative scalars.")
    subtotal = np.bincount(group, weights=w, minlength=len(count)).astype(float, copy=False)
    for name, moment in moments.items():
        moment.add(data[name][valid], group, w, subtotal, weight)
    weight += subtotal


def chunked_profile(
    chunks: Iterable[_Chunk],
    axes: Any,
    fields: Sequence[str] = (),
    *,
    weight_field: str | None = None,
    include_rightmost: bool = True,
) -> dict[str, Any]:
    """Consume a single pass of aligned particle blocks on fixed bin edges.

    Each block maps column names to real arrays. An empty input should yield
    one zero-length block to specify its units and component counts. Axis
    names follow mapping order. Numeric edges use the first block's units
    after removing cosmological factors. Scalar fields and vectors are
    reduced component by component. Out-of-range and nonfinite coordinates
    are excluded. Count and sum include zero-weight rows. The optional
    weights must be finite and nonnegative. m2 is sum(w*(x-mean)**2).
    Variance divides by total weight. Mean, variance and standard deviation
    are undefined at zero weight. This stream does not store membership,
    compute quantiles or infer global boundaries.
    """
    specs = _specs(axes)
    names = _names(fields)
    if weight_field is not None:
        _check_names(weight_field)
    if not isinstance(include_rightmost, bool):
        raise ValueError("include_rightmost must be Boolean.")
    stream = iter(chunks)
    first = next(stream, None)
    if first is None:
        raise ValueError("Supply a first particle block, even for zero rows.")
    keys = _required(specs, names, weight_field)
    targets = {k: _physical_unit(_unit(first[k])) for k in keys}
    bins = tuple(_axis(k, e, targets[k], include_rightmost) for k, e in specs)
    shape = tuple(axis.nbins for axis in bins)
    count = np.zeros(int(np.prod(shape)), dtype=np.int64)
    weight = np.zeros(len(count))
    moments = {k: _Moments(len(count), np.shape(first[k])[1:]) for k in names}
    native = _native_moments()
    edges = tuple(np.asarray(axis.edges) for axis in bins)
    states = [(m.origin, m.mean, m.m2, m.total, m.weighted) for m in moments.values()]
    total = 0
    blocks = chain((first,), stream)
    del first
    for chunk in blocks:
        data = {k: _column(chunk, k, u, borrow_single=native is not None) for k, u in targets.items()}
        total += len(data[bins[0].alias])
        if native is None or not all(a.flags.aligned for a in data.values()):
            _add_numpy(
                {k: np.asarray(v, dtype=float) for k, v in data.items()}, bins, weight_field, count, weight, moments
            )
        else:
            native(
                [data[axis.alias] for axis in bins],
                edges,
                include_rightmost,
                None if weight_field is None else data[weight_field],
                [data[k] for k in names],
                count,
                weight,
                states,
            )
    wunit = targets[weight_field] if weight_field is not None else units.Unit("1")
    return {
        "axes": tuple(axis.alias for axis in bins),
        "edges": tuple(SimArray(e, axis.units, copy=False) for e, axis in zip(edges, bins, strict=True)),
        "include_rightmost": tuple(axis.include_rightmost for axis in bins),
        "total_count": total,
        "excluded_count": total - int(count.sum()),
        "count": count.reshape(shape),
        "weight": SimArray(weight.reshape(shape), wunit, copy=False),
        "weight_field": weight_field,
        "fields": {k: m.result(shape, weight, targets[k], wunit) for k, m in moments.items()},
    }


def _required(specs: _Axes, fields: tuple[str, ...], weight_field: str | None) -> tuple[str, ...]:
    names = [k for k, _ in specs]
    names.extend(fields)
    if weight_field is not None:
        names.append(weight_field)
    return tuple(dict.fromkeys(names))


@PropertyBase.dataclass
class ChunkedProfile(PropertyBase[dict[str, Any]]):
    """Apply chunked_profile on the selected snapshot with explicit edges.

    Supply an ordered mapping of axis names to fixed boundaries. Select and
    center the full snapshot before iterating over it. Use chunked_profile
    with iter_hdf5_particles for bounded reads of disk-backed columns.
    """

    signature_name = "pynbodyext.properties.ChunkedProfile"
    axes: Any = Param.static()
    fields: Sequence[str] = ()
    weight_field: str | None = Param.static(default=None, kw_only=True)
    chunk_size: int = Param.static(default=_DEFAULT_SIZE, kw_only=True)
    include_rightmost: bool = Param.static(default=True, kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.chunk_size, "chunk_size")
        self.axes = _specs(self.axes)
        self.fields = _names(self.fields)
        record_init_value(self, "axes", self.axes)
        record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        keys = _required(params.axes, params.fields, params.weight_field)
        chunks = iter_particle_chunks(sim, keys, chunk_size=params.chunk_size)
        return chunked_profile(
            chunks,
            params.axes,
            params.fields,
            weight_field=params.weight_field,
            include_rightmost=params.include_rightmost,
        )
