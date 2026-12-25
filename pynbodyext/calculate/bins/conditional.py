"""Distributions along one axis of a shared detached grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext._assembly import resolve_post
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import grid_context, increasing_edges as _boundaries, physical_unit, scalar_in_units

from ._values import _array, _reject_masked, _unit
from .arrays import BinsArray

if TYPE_CHECKING:
    from pynbodyext.extensions.posts.conditional import Conditional as Conditional


def _physical(raw: np.ndarray, source: Any, context: Any) -> tuple[np.ndarray, Any]:
    unit = _unit(source)
    physical = physical_unit(unit)
    if isinstance(context, BinsArray) and context.bins is not None:
        factors = grid_context(context.bins)
    else:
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
    if not is_integer(axis) or not -ndim <= axis < ndim:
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

    Parameters
    ----------
    values : array-like
        Finite nonnegative additive weights, such as total mass per cell.
    axis : int or str
        Dimension to normalize, or an axis name on a binned array.
    edges : array-like, optional
        Increasing bin boundaries for unlabelled input.
    threshold : scalar, optional
        A matched boundary in physical axis units.
    per_dex : bool, optional
        Divide by logarithmic width. Requires strictly positive edges.
    numerator : array-like, optional
        Aligned additive sums, zero wherever values is zero.

    Returns
    -------
    dict
        Fractions, densities, totals and two inclusive cumulative distributions.
        A supplied numerator adds forward_mean and reverse_mean.

    See Also
    --------
    ConditionalDistribution : Apply the normalization to a planned bin field.

    Notes
    -----
    At fixed other indices let W = sum_i w_i. Then p_i = w_i/W and
    density_i = p_i / (edge[i+1] - edge[i]), using log10 edges per dex.
    A cumulative mean divides accumulated numerator by accumulated weight.
    Zero denominators yield NaN.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import conditional_distribution
    >>> d = conditional_distribution([1, 3], 0, [0, 1, 4])
    >>> np.testing.assert_allclose(d["density"], [0.25, 0.25])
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
        cut = scalar_in_units(threshold, unit, "threshold")
        match = np.flatnonzero(np.isclose(edge, cut, rtol=1e-12, atol=0))
        if len(match) != 1:
            raise ValueError("Threshold must coincide with one unique bin edge.")
        start = int(match[0])
        result["threshold"] = SimArray(edge[start], unit)
        above = np.take(w, np.arange(start, len(widths)), axis=i).sum(axis=i)
        result["above_fraction"] = SimArray(_divide(above, total.squeeze(i)), "1")
    return result


def __getattr__(name: str) -> Any:
    if name == "Conditional":
        return resolve_post("value.conditional")
    raise AttributeError(name)


def __dir__() -> list[str]:
    return sorted([*globals(), "Conditional"])
