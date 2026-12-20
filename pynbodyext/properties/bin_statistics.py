"""Common-member extrema and conditional statistics for additive binned data."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, BinsArray, CalculatorBase, Param, PostprocessorBase, PropertyBase
from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.util.arrays import _id_array

from ._gas import _boundaries
from .clump_catalogue import _members
from .clumps import ParticleClumps
from .columns import _scalar
from .fields import _physical_unit, _read
from .products import _reject_masked, _unit

__all__ = ["ParticleExtrema", "sample_at_extrema", "ConditionalDistribution", "conditional_distribution"]


def _integer_column(values: Any, name: str) -> np.ndarray:
    ids = _id_array(values, name)
    if ids.dtype.kind == "O":
        # Python lists can mix small and unsigned 64-bit IDs, which
        # np.asarray would otherwise promote to floating point.
        dtype = np.uint64 if len(ids) and min(ids) >= 0 else np.int64
        try:
            return ids.astype(dtype)
        except OverflowError as exc:
            raise ValueError(f"{name} must fit one 64-bit integer type.") from exc
    return ids


def _array(values: Any) -> np.ndarray:
    _reject_masked(values)
    data = np.asarray(values)
    if data.dtype.kind not in "iuf":
        raise ValueError("Supply real numeric values.")
    return data


def _indices(values: np.ndarray, groups: Any, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return group labels, winning member rows and tie counts in group shape."""
    n = len(values)
    if isinstance(groups, Mapping):
        labels = _array(groups["labels"])
        if labels.ndim != 2 or labels.shape[1] != n or labels.dtype.kind not in "iu":
            raise ValueError("Expected one clump label per particle and level.")
        keys = np.arange(1, len(groups["parent"]) + 1)
        index = np.full(len(keys), -1)
        ties = np.zeros(len(keys), dtype=np.intp)
        for group, rows in _members(groups, labels):
            finite = rows[np.isfinite(values[rows])]
            if len(finite):
                op = np.argmax if mode == "max" else np.argmin
                winner = finite[op(values[finite])]
                index[group] = winner
                ties[group] = np.count_nonzero(values[finite] == values[winner])
        return keys, index, ties

    if isinstance(groups, BinNDResult):
        assigned = groups.model.particle_bin
        if assigned is None or assigned.shape != (n,):
            raise ValueError("Extrema require the original particle membership in the same selection.")
        rows = np.flatnonzero(assigned >= 0)
        slot = assigned[rows]
        keys = np.arange(groups.nbins).reshape(groups.shape_bins)
    else:
        _reject_masked(groups)
        raw = _integer_column(groups, "labels")
        if len(raw) != n or np.any(raw < 0):
            raise ValueError("Supply one nonnegative integer label per member.")
        rows = np.flatnonzero(raw)
        unique = np.unique(raw[rows], return_inverse=True)
        keys = unique[0]
        slot = unique[1]
    valid = np.isfinite(values[rows])
    rows, slot = rows[valid], slot[valid]
    # Initialize occupied slots from a member, avoiding float sentinels
    # that would round large integer values. Resolve ties by input order.
    best = np.empty(keys.size, dtype=values.dtype)
    best[slot] = values[rows]
    operation = np.maximum if mode == "max" else np.minimum
    operation.at(best, slot, values[rows])
    chosen = best[slot] == values[rows]
    index = np.full(keys.size, n, dtype=np.intp)
    np.minimum.at(index, slot[chosen], rows[chosen])
    index[index == n] = -1
    ties = np.bincount(slot[chosen], minlength=keys.size)
    return keys, index.reshape(keys.shape), ties.reshape(keys.shape)


def sample_at_extrema(
    values: Any, groups: Any, fields: Mapping[str, Any] | None = None, *, ids: Any = None, mode: str = "max"
) -> dict[str, Any]:
    """Sample aligned arrays at a common maximum or minimum in each group.

    Use a live BinNDResult, a ParticleClumps result or one integer label per
    member (zero denotes background). Bin group_id is zero based in grid
    shape. Label groups keep sorted positive IDs. Every clump level is kept.
    Nonfinite targets do not compete. Among equal values the first member
    in input order wins, even if its companion fields are missing.

    Empty groups have index -1, valid=False, zero tie count, NaN floating
    samples and zero integer placeholders. Consult valid for genuine ID zero.
    No snapshot is required when supplying aligned arrays and raw labels.
    """
    data = _array(values)
    if data.ndim != 1 or mode not in ("max", "min"):
        raise ValueError("Supply a scalar target per member and mode 'max' or 'min'.")
    keys, index, ties = _indices(data, groups, mode)
    valid = index >= 0

    def gather(field: Any) -> np.ndarray:
        array = _array(field)
        if array.shape[:1] != data.shape:
            raise ValueError("Companion fields must share the target's first dimension.")
        out = np.full((*index.shape, *array.shape[1:]), np.nan if array.dtype.kind == "f" else 0, dtype=array.dtype)
        out[valid] = array[index[valid]]
        return SimArray(out, field.units) if units.has_unit(field) else out

    result: dict[str, Any] = {
        "group_id": keys,
        "index": index,
        "valid": valid,
        "tie_count": ties,
        "value": gather(values),
        "fields": {key: gather(array) for key, array in (fields or {}).items()},
    }
    if ids is not None:
        _reject_masked(ids)
        result["id"] = gather(_integer_column(ids, "ids"))
    return result


@PropertyBase.dataclass
class ParticleExtrema(PropertyBase[dict[str, Any]]):
    """Save a common member's fields while the particle selection is available.

    Pass a bin or ParticleClumps calculator, then a scalar field name. Apply
    filters and transforms to the whole measurement. Set id_field=None for
    data without particle IDs. Positions, velocities, densities and masses
    follow the physical unit conventions of ParticleDeposit.
    """

    signature_name = "pynbodyext.properties.ParticleExtrema"
    groups: Param[Any]
    field: str
    fields: Sequence[str] = ("pos",)
    mode: str = Param.static(default="max", kw_only=True)
    id_field: str | None = Param.static(default="iord", kw_only=True)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.groups, CalculatorBase)
            or self.groups.scope.transforms
            or self.groups.scope.filter is not None
        ):
            raise ValueError("Apply scope to ParticleExtrema and supply a bin or ParticleClumps calculator.")
        if isinstance(self.fields, str) or self.mode not in ("min", "max"):
            raise ValueError("Provide a sequence of fields and mode 'min' or 'max'.")
        names = (self.field, *self.fields) if self.id_field is None else (self.field, self.id_field, *self.fields)
        if any(not isinstance(k, str) or not k.strip() for k in names) or len(set(self.fields)) != len(self.fields):
            raise ValueError("Use nonempty field names without duplicate companions.")
        self.fields = tuple(self.fields)
        record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        if not isinstance(params.groups, BinNDResult) and not isinstance(self.groups, ParticleClumps):
            raise ValueError("Supply bins or ParticleClumps.")
        with sim.lazy_derive_off:
            ids = sim[params.id_field] if params.id_field else None

        def read(name: str) -> Any:
            if name == params.id_field:
                return ids
            with sim.lazy_derive_off:
                column = sim[name]
            if column.dtype.kind in "iu" and _unit(column) == units.Unit("1"):
                return column
            values, unit = _read(sim, name, None, allow_missing=True)
            return SimArray(values, unit)

        return sample_at_extrema(
            read(params.field), params.groups, {k: read(k) for k in params.fields}, ids=ids, mode=params.mode
        )


def _physical(raw: np.ndarray, source: Any, context: Any) -> tuple[np.ndarray, Any]:
    unit = _unit(source)
    physical = _physical_unit(unit)
    factors = context.conversion_context() if hasattr(context, "conversion_context") else {}
    scale = unit.ratio(physical, **factors)
    return (raw if scale == 1 else raw * scale), physical


def _additive(values: Any) -> tuple[np.ndarray, Any]:
    raw = _array(values).astype(float, copy=False)
    if isinstance(values, BinsArray) and values.shape_bins:
        if values.mode != "sum" and values.name != "count":
            raise ValueError("Supply additive sums or counts, not binned averages.")
        if raw.shape != values.shape_bins:
            raise ValueError("Use a scalar sum per cell.")
        if np.isnan(raw).any():
            # The sum query represents an empty cell by NaN. A missing
            # measurement in an occupied cell must never silently become zero.
            count = np.asarray(values.bins["count"])
            raw = np.where((count == 0) & np.isnan(raw), 0.0, raw)
    if raw.ndim < 1 or not np.isfinite(raw).all():
        raise ValueError("Supply finite sums. Resolve missing cells before normalization.")
    return _physical(raw, values, values)


def _axis_info(values: Any, axis: int | str, edges: Any) -> tuple[int, np.ndarray, Any]:
    aliases = getattr(values, "axis_aliases", ())
    if isinstance(axis, str) and axis in aliases:
        axis = aliases.index(axis)
    ndim = np.ndim(values)
    if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool) or not -ndim <= axis < ndim:
        raise ValueError("Choose an existing axis by index or bin alias.")
    i = int(axis) % ndim
    if aliases:
        if edges is not None:
            raise ValueError("Binned sums already define their edges.")
        edges = values.bins.axes[i].edges
    if edges is None:
        raise ValueError("Supply continuous edges for the selected axis.")
    _reject_masked(edges)
    edge = _boundaries(edges, "edges")
    if len(edge) != np.shape(values)[i] + 1 or len(edge) < 2:
        raise ValueError("Supply one more edge than cells.")
    edge, unit = _physical(edge, edges, values if aliases else edges)
    return i, edge, unit


def _divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def conditional_distribution(
    values: Any,
    axis: int | str,
    edges: Any = None,
    *,
    threshold: Any = None,
    per_dex: bool = False,
    numerator: Any = None,
) -> dict[str, Any]:
    """Normalize nonnegative cell sums along one axis, keeping other axes fixed.

    A BinsArray from a sum or count provides its own edges and aliases.
    Otherwise supply an array, axis index and physical edges. fraction is
    the share per bin. density divides by linear width or by dex (per_dex=True).
    forward and reverse include the current cell. above_fraction sums cells
    starting at or above a threshold on a known edge, without interpolating
    inside cells. Empty slices have undefined fractions.

    Supply the separately summed numerator (e.g. sum of mass times velocity)
    to get both cumulative weighted means. The denominator is values.
    """
    w, wunit = _additive(values)
    if np.any(w < 0) or not isinstance(per_dex, bool):
        raise ValueError("Supply nonnegative weights and a boolean per_dex option.")
    i, edge, unit = _axis_info(values, axis, edges)
    if per_dex and edge[0] <= 0:
        raise ValueError("Per-dex densities require positive edges.")
    widths = np.diff(np.log10(edge) if per_dex else edge)
    shape = [1] * w.ndim
    shape[i] = len(widths)
    total = w.sum(axis=i, keepdims=True)
    fraction = _divide(w, total)
    result: dict[str, Any] = {
        "axis": i,
        "edges": SimArray(edge.copy(), unit),
        "per_dex": per_dex,
        "total": SimArray(total.squeeze(i), wunit),
        "fraction": SimArray(fraction, "1"),
        "density": SimArray(fraction / widths.reshape(shape), units.Unit("1") if per_dex else unit**-1),
    }
    if numerator is not None:
        num, nunit = _additive(numerator)
        if num.shape != w.shape or np.any((w == 0) & (num != 0)):
            raise ValueError("Supply aligned numerator sums with zeros at zero weight.")
        if (
            isinstance(numerator, BinsArray)
            and numerator.shape_bins
            and numerator.bins is not getattr(values, "bins", None)
        ):
            raise ValueError("Use numerator and weights from the same bin grid.")
    for name, step in (("forward", 1), ("reverse", -1)):
        view = (slice(None),) * i + (slice(None, None, step),)
        summed = w[view].cumsum(axis=i)[view]
        result[name + "_sum"] = SimArray(summed, wunit)
        result[name] = SimArray(_divide(summed, total), "1")
        if numerator is not None:
            accumulated = num[view].cumsum(axis=i)[view]
            result[name + "_numerator"] = SimArray(accumulated, nunit)
            result[name + "_mean"] = SimArray(_divide(accumulated, summed), nunit / wunit)
    if threshold is not None:
        cut = _scalar(threshold, unit, "threshold")
        match = np.flatnonzero(np.isclose(edge, cut, rtol=1e-12, atol=0))
        if len(match) != 1:
            raise ValueError("Threshold must coincide with one unique bin edge.")
        start = int(match[0])
        result["threshold"] = SimArray(edge[start], unit)
        above = np.take(w, np.arange(start, len(widths)), axis=i).sum(axis=i)
        result["above_fraction"] = SimArray(_divide(above, total.squeeze(i)), "1")
    return result


@PostprocessorBase.dataclass
class ConditionalDistribution(PostprocessorBase[dict[str, Any]]):
    """Read an additive query from bins or a named field in a detached grid."""

    signature_name = "pynbodyext.properties.ConditionalDistribution"
    axis: int | str
    field: str = "mass.sum"
    threshold: Any = None
    per_dex: bool = False
    numerator: str | None = None

    def process(self, value: Any) -> dict[str, Any]:
        axis = self.axis
        edges = None
        if isinstance(value, Mapping):
            axes = tuple(value["axes"])
            shape = tuple(len(e) - 1 for e in value["edges"])
            for key in (self.field, self.numerator):
                if key is not None and (
                    np.shape(value[key]) != shape
                    or ("cell_measure" in value and (key == "density" or (key == "values" and "weight" in value)))
                ):
                    raise ValueError("Select scalar additive totals rather than densities or means.")
            if isinstance(axis, str):
                axis = axes.index(axis)
            if not -len(axes) <= axis < len(axes):
                raise ValueError("Choose an existing grid axis.")
            edges = value["edges"][axis]
        return conditional_distribution(
            value[self.field],
            axis,
            edges,
            threshold=self.threshold,
            per_dex=self.per_dex,
            numerator=None if self.numerator is None else value[self.numerator],
        )
