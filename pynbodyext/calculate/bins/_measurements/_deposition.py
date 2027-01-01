"""Conservative cell assignments shared by scalar grid queries and particle products."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins._projection import _edges_kpc
from pynbodyext.calculate.bins._sph.geometry import SPATIAL
from pynbodyext.kernels.grids import _BATCH, _accumulate, _kernel_pairs, _mean, _Pairs, _scale, _stencil
from pynbodyext.util._particle_fields import _read, gas_scalar
from pynbodyext.util.arrays import wrap_axis
from pynbodyext.util.deps import _native_symbol

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _sph_stencil(
    points: np.ndarray,
    h: np.ndarray,
    edges: tuple[np.ndarray, ...],
    measure: np.ndarray,
    periodic: bool,
    *,
    batch: int = _BATCH,
) -> _Pairs:
    """Normalize a centre quadrature separately for each source particle."""
    if len(edges) < 2:
        raise ValueError("SPH deposition needs two or three spatial axes.")
    grid = np.empty((*measure.shape, len(edges)))
    for i, centres in enumerate(np.ix_(*[(e[:-1] + e[1:]) / 2 for e in edges])):
        grid[..., i] = centres
    grid = grid.reshape(-1, len(edges))
    box = np.array([e[-1] - e[0] for e in edges]) if periodic else None
    resolved = np.zeros(len(points), dtype=bool)
    for row, dest, kernel in _kernel_pairs(points, h, grid, box, batch=batch):
        weight = kernel * measure.ravel()[dest]
        if len(row):
            offset = row[0]
            total = np.bincount(row - offset, weights=weight)
            resolved[row] = True
            yield row, dest, weight / total[row - offset]
    # A subcell kernel can miss every centre. Use the same point assignment
    # as CIC so its extensive quantity is still represented.
    missing = np.flatnonzero(~resolved)
    for row, dest, weight in _stencil(points[missing], edges, "cic", periodic, batch=batch):
        yield missing[row], dest, weight


def _native_deposition() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None:
    return _native_symbol("sph_deposit")


def _positions(
    columns: tuple[np.ndarray, ...], selection: np.ndarray | slice, edges: tuple[np.ndarray, ...], periodic: bool
) -> np.ndarray:
    # Convert only the required CIC rows, before wrapping or interpolation.
    points = np.stack([col[selection] for col in columns], axis=1, dtype=float)
    if periodic:
        for col, edge in zip(points.T, edges, strict=True):
            wrap_axis(col, edge)
    return points


def _assign(
    sim: SimSnap,
    axes: tuple[str, ...],
    edges: tuple[np.ndarray, ...],
    measure: np.ndarray,
    group: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray | None,
    method: str,
    smooth_field: str,
    periodic: bool,
    batch: int,
    borrow_single: bool,
) -> tuple[np.ndarray, np.ndarray]:
    pairs: _Pairs
    if method == "ngp" and not periodic:
        rows = np.flatnonzero(group >= 0)
        pairs = iter([(rows, group[rows], np.ones(len(rows)))])
        return _accumulate(values, pairs, measure.size, weights)

    columns = tuple(
        gas_scalar(sim, key, "kpc", signed=True, readonly=True, borrow_single=borrow_single) for key in axes
    )
    if method == "sph":
        h = gas_scalar(sim, smooth_field, "kpc", positive=True, readonly=True, borrow_single=borrow_single)
        kernel = _native_deposition()
        if kernel is not None and len(edges) in (2, 3) and values.ndim <= 2 and group.dtype == np.intp:
            projected = None
            if len(edges) == 2:
                from pynbody.sph.kernels import CubicSplineKernel

                projected = np.asarray(CubicSplineKernel().projection().get_samples(), dtype=float)
            result = kernel(
                columns, h, edges, measure, periodic, values, weights, projected, None if periodic else group
            )
            if result is not None:
                total, norm, missing = result
                # As in _sph_stencil, resolve subcell misses by CIC only after
                # all particles with sampled supports, preserving summation order.
                pairs = iter(())
                if len(missing):
                    points = _positions(columns, missing, edges, periodic)
                    cic = _stencil(points, edges, "cic", periodic, batch=batch)
                    pairs = ((missing[row], cell, weight) for row, cell, weight in cic)
                return _accumulate(values, pairs, measure.size, weights, initial=(total, norm))

    keep = slice(None) if periodic else group >= 0
    points = _positions(columns, keep, edges, periodic)
    if method == "sph":
        pairs = _sph_stencil(points, np.asarray(h[keep], dtype=float), edges, measure, periodic, batch=batch)
    else:
        pairs = _stencil(points, edges, method, periodic, batch=batch)
    return _accumulate(values[keep], pairs, measure.size, None if weights is None else weights[keep])


def validate_options(method: str, periodic: bool) -> None:
    if method not in ("ngp", "cic", "sph"):
        raise ValueError("method must be 'ngp', 'cic' or 'sph'.")
    if not isinstance(periodic, bool):
        raise ValueError("periodic must be a boolean.")


def deposit_fields(
    bins: ParticleInputs,
    *,
    field: str | SimArray,
    method: str,
    weight_field: str | SimArray | None,
    field_units: str | None,
    smooth_field: str,
    periodic: bool,
    scalar_only: bool,
    batch: int = _BATCH,
) -> dict[str, Any]:
    """Distribute selected particle centres, or all wrapped centres on a periodic grid."""
    sim = bins.sim
    axes = tuple(axis.prop for axis in bins.axes)
    if len(set(axes)) != len(axes) or any(a not in SPATIAL for a in axes):
        raise ValueError("Use distinct Cartesian bin axes.")
    edges = tuple(_edges_kpc(sim, bins, i) for i in range(bins.ndim))
    measure = np.diff(edges[0])
    for edge in edges[1:]:
        measure = np.multiply.outer(measure, np.diff(edge))
    if not np.isfinite(measure).all() or np.any(measure <= 0):
        raise ValueError("Cell measures must be positive and finite.")
    borrow_single = method == "sph" and _native_symbol("sph_deposit_float32", False)

    def column(source: str | SimArray, target: str | None) -> tuple[np.ndarray, Any]:
        if isinstance(source, str):
            return _read(sim, source, target, readonly=True, borrow_single=borrow_single)
        unit = units.Unit("Msol" if target is None else target)
        values = gas_scalar(sim, source, unit, role="Species mass", readonly=True, borrow_single=borrow_single)
        return values, unit

    values, unit = column(field, field_units)
    if scalar_only and values.ndim != 1:
        raise ValueError("Deposit queries require a scalar field. Use ParticleDeposit for vectors.")
    weights = None
    if weight_field is not None:
        weights, wunit = column(weight_field, None)
        if weights.ndim != 1 or np.any(weights < 0):
            raise ValueError("A weight field must consist of nonnegative scalars.")
    group = bins.model.particle_bin
    if group is None:
        raise ValueError("Depositing a field requires particle membership.")
    total, norm = _assign(
        sim, axes, edges, measure, group, values, weights, method, smooth_field, periodic, batch, borrow_single
    )
    shape = (*measure.shape, *values.shape[1:])
    lengths = tuple(SimArray(e, "kpc") for e in edges)
    result: dict[str, Any] = {
        "axes": axes,
        "edges": lengths,
        "periodic": periodic,
        "method": method,
        "include_rightmost": tuple(a.include_rightmost for a in bins.axes),
        "cell_measure": SimArray(measure, units.kpc**bins.ndim, copy=False),
    }
    for name, axis, edge in zip(SPATIAL[: bins.ndim], axes, lengths, strict=True):
        result[f"{name}_axis"] = axis
        result[f"{name}_edges"] = edge
    if weights is None:
        result["values"] = SimArray(total.reshape(shape), unit, copy=False)
        result["density"] = SimArray(
            _scale(total, 1.0 / measure.ravel()).reshape(shape), unit / units.kpc**bins.ndim, copy=False
        )
    else:
        result["weight"] = SimArray(norm.reshape(measure.shape), wunit, copy=False)
        result["values"] = SimArray(_mean(total, norm).reshape(shape), unit, copy=False)
    return result
