"""Scalar projections from one live grid, with static, replayable selection metadata."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.filters import FilterBase
from pynbodyext.calculate.nodes.transforms import TransformBase
from pynbodyext.util.arrays import grid_context, scaled_values

from ._adapters.query_metadata import PROJECTION_TAG as _TAG, decode_fill, encode_fill, is_projection as is_projection
from .arrays import BinsArray
from .extensions import BinQuery, decode_key, encode_key, query_name


@dataclass(frozen=True, slots=True)
class PerBin:
    """Request one numeric scalar from a calculator on each occupied cell.

    Parameters
    ----------
    calculator : CalculatorBase
        Independent measurement applied to the particle subset.
    unit : str, optional
        Convert physical values to this output unit.
    empty : int or float, optional
        Finite value in the output unit for unoccupied cells. None retains NaN.

    Notes
    -----
    Use per_bin to configure a column. A physically undefined measurement in
    an occupied bin remains undefined. No particle is used to infer the unit
    of an entirely empty selection.

    Examples
    --------
    >>> from pynbodyext.calculate import per_bin
    >>> from pynbodyext.properties import ParamSum
    >>> assert per_bin(ParamSum("mass"), unit="Msol").unit == "Msol"
    """

    calculator: CalculatorBase[Any, Any]
    unit: str | None = None
    empty: int | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.calculator, CalculatorBase) or isinstance(self.calculator, (FilterBase, TransformBase)):
            raise TypeError("Supply a measurement calculator. Apply filters and transforms to the grid.")
        if self.unit is not None:
            if not isinstance(self.unit, str) or not self.unit.strip():
                raise TypeError("unit must be a nonempty unit string.")
            units.Unit(self.unit)
        if self.empty is not None:
            if isinstance(self.empty, (bool, np.bool_, np.timedelta64)):
                raise ValueError("empty must be a finite number or None for NaN.")
            if isinstance(self.empty, (int, np.integer)):
                value = int(self.empty)
                if not -(2**63) <= value < 2**64:
                    raise ValueError("An integer empty value must fit int64 or uint64.")
                object.__setattr__(self, "empty", value)
            elif isinstance(self.empty, (float, np.floating)) and math.isfinite(self.empty):
                object.__setattr__(self, "empty", float(self.empty))
            else:
                raise ValueError("empty must be a finite number or None for NaN.")

    def encoded(self) -> tuple[str, str, str | None, int | str | None]:
        """Identify a scalar projection without embedding a live calculator in a Post."""
        return _TAG, self.calculator._checked_signature().hash, self.unit, encode_fill(self.empty)


ColumnKey: TypeAlias = str | BinQuery[Any] | CalculatorBase[Any, Any] | PerBin


def per_bin(
    calculator: CalculatorBase[Any, Any], *, unit: str | None = None, empty: int | float | None = None
) -> PerBin:
    """Configure a scalar calculator column with an output unit and an empty-cell policy.

    Parameters
    ----------
    calculator : CalculatorBase
        Measurement returning a single number on each nonempty particle subset.
    unit : str, optional
        Target unit compatible with measured values. Also labels an entirely empty grid.
    empty : int or float, optional
        Finite fill value in the target unit. None keeps NaN in unoccupied cells.

    Returns
    -------
    PerBin
        Column request for indexing a plan or grid and for named selection.

    Notes
    -----
    Passing a calculator directly uses the default settings. Use a native
    statistic or derived query for vectorized measurements. For a fixed array
    per occupied cell, use grid.queries.apply instead of a scalar projection.
    If NaN would round large integers, supply a compatible integer fill
    to preserve the exact values of occupied cells.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D, per_bin
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(star=1)
    >>> sim["mass"].units = "Msol"
    >>> sim["mass"][:] = 3
    >>> plan = Bin1D("x", edges=[-1, 1, 2])
    >>> data = plan.select(total=per_bin(ParamSum("mass"), unit="Msol", empty=0))(sim)
    >>> assert data["total"].tolist() == [3, 0]
    """
    return PerBin(calculator, unit, empty)


def projection(key: ColumnKey) -> tuple[Any, Any]:
    """Keep the dependency on the grid and only immutable settings on the consumer."""
    if isinstance(key, (str, BinQuery)):
        return key, encode_key(key)
    request = key if isinstance(key, PerBin) else per_bin(key)
    return request.calculator, request.encoded()


def column_name(key: Any) -> str:
    """Return the original measurement identity, independent of optional aliases."""
    if is_projection(key):
        _, digest, unit, empty = key
        return f"per_bin({digest}, unit={unit!r}, empty={decode_fill(empty)!r})"
    return query_name(key)


def require_exact_integer_promotion(values: np.ndarray, dtype: Any = np.float64) -> None:
    """Forbid silent rounding when NaN, scaling or mixed dtypes require a float."""
    if values.dtype.kind not in "iu" or np.dtype(dtype).kind not in "fc":
        return
    floating = np.finfo(dtype)
    if values.dtype.itemsize * 8 <= floating.nmant + 1:
        return
    # The exclusive upper bound is an exact power of two. An integer maximum
    # can round up to it and then saturate back to the original value. The
    # lower bound is already exact unless conversion overflows to -inf.
    upper = float(np.iinfo(values.dtype).max + 1)
    with np.errstate(over="ignore"):
        promoted = values.astype(floating.dtype)
        if np.isfinite(promoted).all() and (promoted < upper).all():
            if np.array_equal(values, promoted.astype(values.dtype)):
                return
    raise ValueError(
        "Per-bin integer values cannot be represented exactly in the promoted dtype. "
        "For integer outputs with empty bins supply a compatible integer fill."
    )


def filled_column(values: Any, occupied: np.ndarray, empty: int | float | None) -> SimArray:
    """Replace empty cells only, keeping the chosen fill and measured values exact."""
    if empty is not None and not occupied.any():
        data = np.full(occupied.shape, empty)
    else:
        dtype = np.min_scalar_type(empty) if isinstance(empty, int) else None
        if isinstance(empty, int) and values.dtype.kind == "i" and 0 <= empty < 2**63:
            dtype = np.min_scalar_type(-empty - 1)
        fill = np.asarray(np.nan if empty is None else empty, dtype=dtype)
        data = np.where(occupied, np.asarray(values), fill)
        require_exact_integer_promotion(np.asarray(values), data.dtype)
        require_exact_integer_promotion(fill, data.dtype)
    return SimArray(data, values.units, sim=values.sim)


def measured_column(grid: Any, encoded: Any) -> BinsArray:
    """Read the eager result without invoking the calculator outside its scope."""
    if not is_projection(encoded):
        return grid[decode_key(encoded)]
    return grid._query_service.project_calculator(encoded)


def projected_column(grid: Any, encoded: Any) -> BinsArray:
    """Render the stored scalar once per projection, including its empty-cell policy."""
    _, digest, unit, fill = encoded
    empty = decode_fill(fill)
    raw = grid._query_service.measured_calculator(digest)
    if raw.shape != grid.shape_bins or raw.dtype.kind not in "biufc":
        raise TypeError("A calculator column requires a numeric scalar per bin. Use grid.queries.apply for arrays.")
    values = raw
    if unit is not None or empty is not None or raw.dtype.kind in "iu":
        occupied = (np.diff(grid.model.bin_indptr) > 0).reshape(grid.shape_bins)
        if unit is not None:
            if not occupied.any():
                values = SimArray(np.full(raw.shape, np.nan), unit)
            else:
                if not units.has_unit(raw):
                    raise ValueError("Cannot convert a unitless result to the requested unit.")
                try:
                    target = units.Unit(unit)
                    scale = 1.0 if raw.units == target else raw.units.ratio(target, **grid_context(grid))
                except units.UnitsException as exc:
                    raise ValueError(f"Incompatible per-bin unit {unit!r}.") from exc
                if scale != 1:
                    require_exact_integer_promotion(np.asarray(raw))
                values = SimArray(scaled_values(np.asarray(raw), scale), unit, sim=raw.sim)
        if not occupied.all():
            values = filled_column(values, occupied, empty)
    return BinsArray(grid, values, name=column_name(encoded), provenance={"per_bin": encoded})


def live_column(grid: Any, key: PerBin) -> BinsArray:
    """Use the normal apply cache so several projections share one execution."""
    encoded = key.encoded()
    grid._query_service.apply(key.calculator, _prepare=True)
    return grid._query_service.project_calculator(encoded)
