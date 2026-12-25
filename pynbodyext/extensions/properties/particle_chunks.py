"""Stream fixed-bin particle statistics without retaining a global membership table."""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._membership import assign_labels
from pynbodyext.calculate.bins._values import _reject_masked, _unit
from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import check_field_names
from pynbodyext.util.arrays import (
    increasing_edges as _boundaries,
    physical_unit as _physical_unit,
    scalar_in_units as _scalar,
)
from pynbodyext.util.deps import _native_symbol

__all__ = ["ChunkedProfile", "chunked_profile", "iter_particle_chunks"]

_Chunk: TypeAlias = Mapping[str, Any]
_Axes: TypeAlias = tuple[tuple[str, tuple[Any, ...]], ...]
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


def iter_particle_chunks(
    source: SimSnap | _Chunk, fields: Iterable[str], *, chunk_size: int = _DEFAULT_SIZE
) -> Iterator[_Chunk]:
    """Yield aligned rows of the requested columns in selection order.

    Parameters
    ----------
    source : snapshot or mapping
        Aligned particle columns.
    fields : iterable of str
        Source names to select.
    chunk_size : int, optional
        Maximum rows per piece.

    Yields
    ------
    dict
        Aligned field slices.

    See Also
    --------
    chunked_profile : Accumulate totals from successive chunks.

    Notes
    -----
    Block boundaries preserve particle order and carry no spatial meaning.

    Accept a snapshot, a selection, or a mapping of sliceable columns.
    Memory for the reductions scales with block size and bin count. Pynbody
    may still load a whole source field or derive a global quantity. Use
    iter_hdf5_particles when reads themselves must be bounded.

    Examples
    --------
    >>> from pynbodyext.properties import iter_particle_chunks
    >>> blocks = list(iter_particle_chunks({"x": [1, 2, 3]}, ["x"], chunk_size=2))
    >>> assert len(blocks) == 2 and len(blocks[-1]["x"]) == 1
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
    labels, valid = assign_labels(axes, tuple(data[axis.alias] for axis in axes), n)
    return valid, labels if valid.all() else labels[valid]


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
    return _native_symbol("chunk_moments")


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

    Request ``fields=("mass",)`` for mass per bin. No weight column is
    needed for this sum. An exact median cannot be recovered in general
    from the accumulated moments.

    Parameters
    ----------
    chunks : iterable of mappings
        Aligned coordinate and value blocks in a shared frame.
    axes : mapping
        Coordinate names to fixed increasing boundaries in output order.
    fields : sequence of str, optional
        Scalar or vector names for moment estimates. Empty by default.
    weight_field : str, optional
        Nonnegative weight column for moments. Omit for equal weights.
    include_rightmost : bool
        Include the final upper edge by default.

    Returns
    -------
    dict
        ``profile["fields"]["mass"]["sum"]`` gives unweighted mass totals
        when mass is requested. Each field has ``sum``, ``weighted_sum``,
        ``mean``, ``m2``, ``variance`` and ``std`` arrays in axis order with
        vector components last. Sum, mean and std retain the field unit.
        Weighted sum has field times weight units, variance has squared
        field units and m2 also carries the weight unit.

        ``profile["weight"]`` is the per-bin sum of weights, equal to
        ``profile["count"]`` for unit weights. ``weight_field`` records the
        chosen column. ``axes``, ``edges`` and ``include_rightmost`` describe
        the grid. ``total_count`` and ``excluded_count`` count input and
        rejected rows across all blocks.

    See Also
    --------
    iter_hdf5_particles : Stream selected HDF5 columns with explicit units.
    iter_particle_chunks : Produce aligned blocks from columns or a snapshot.

    Notes
    -----
    The weighted population mean is sum(w*x)/sum(w). With ``weight_field="mass"``
    the ``weighted_sum`` of mass is the sum of squared masses. Merging centered
    moments keeps between-block differences even when each block is individually
    constant.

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

    Examples
    --------
    Sum each particle's mass once, including the particle at the upper edge.

    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import chunked_profile, iter_particle_chunks
    >>> data = {"r": SimArray([0.5, 1, 2], "kpc"), "mass": SimArray([2, 3, 4], "Msol")}
    >>> blocks = iter_particle_chunks(data, ("r", "mass"), chunk_size=1)
    >>> profile = chunked_profile(blocks, {"r": [0, 1, 2]}, fields=("mass",))
    >>> assert profile["fields"]["mass"]["sum"].in_units("Msol").tolist() == [2, 7]
    >>> assert profile["weight"].tolist() == [1, 2]

    Use a separate weight column for a weighted mean and population variance.

    >>> data = {"x": [0.0, 1.0], "T": [2.0, 6.0], "w": [1.0, 3.0]}
    >>> blocks = iter_particle_chunks(data, ("x", "T", "w"), chunk_size=1)
    >>> profile = chunked_profile(blocks, {"x": [0, 1]}, ["T"], weight_field="w")
    >>> assert float(profile["fields"]["T"]["mean"][0]) == 5
    >>> assert np.isclose(float(profile["fields"]["T"]["variance"][0]), 3)
    """
    specs = _specs(axes)
    names = _names(fields)
    if weight_field is not None:
        check_field_names(weight_field)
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

    Parameters
    ----------
    axes : mapping
        Axis fields and ordered bin edges.
    fields : sequence of str, optional
        Particle columns to accumulate.
    weight_field : str, optional
        Weights for moments.
    chunk_size : int, optional
        Particle rows per block.
    include_rightmost : bool, optional
        Admit the final outer edge.

    Returns
    -------
    dict
        Evaluating on a snapshot gives counts and requested statistics in axis order.

    See Also
    --------
    chunked_profile : Reduce a pre-existing particle stream.

    Notes
    -----
    Counts add over blocks. A global mean requires accumulated weights across blocks.

    Supply an ordered mapping of axis names to fixed boundaries. Select and
    center the full snapshot before iterating over it. Use chunked_profile
    with iter_hdf5_particles for bounded reads of disk-backed columns.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    The x field is stored in pc.

    >>> from pynbodyext.properties import ChunkedProfile
    >>> profile = ChunkedProfile({"x": [-500, 500, 1500]}, fields=("mass",))
    >>> assert profile(gas)["count"].tolist() == [1, 1]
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
        """Accumulate fixed-bin profile statistics over successive chunks of the selected particles."""
        keys = _required(params.axes, params.fields, params.weight_field)
        chunks = iter_particle_chunks(sim, keys, chunk_size=params.chunk_size)
        return chunked_profile(
            chunks,
            params.axes,
            params.fields,
            weight_field=params.weight_field,
            include_rightmost=params.include_rightmost,
        )
