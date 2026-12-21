"""Conservative cell assignments shared by scalar grid queries and particle products."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import product
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import physical_unit as _physical_unit

from ._gas_maps import _edges_kpc
from ._radial import _readonly_column, gas_scalar
from ._sph_geometry import SPATIAL
from ._sph_scatter import kernel_weights

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult

_Pairs = Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]
_BATCH = 131072


def _read(
    sim: SimSnap,
    name: str,
    target: str | None,
    *,
    allow_missing: bool = False,
    readonly: bool = False,
    borrow_single: bool = False,
) -> tuple[np.ndarray, Any]:
    with sim.lazy_derive_off:
        array = sim[name]
    raw = np.asarray(array)
    if raw.shape[:1] != (len(sim),) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must have one real scalar or array per particle.")
    source = array.units if units.has_unit(array) else units.Unit("1")
    if target is None:
        target = {"mass": "Msol", "rho": "Msol kpc^-3", "vel": "km s^-1", "pos": "kpc"}.get(name)
    unit = _physical_unit(source) if target is None else units.Unit(target)
    scale = source.ratio(unit, **sim.conversion_context())
    if readonly:
        values = _readonly_column(raw, scale, borrow_single=borrow_single)
    else:
        values = np.asarray(raw, dtype=float) * scale
    if not allow_missing and not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite.")
    return values, unit


def _stencil(
    points: np.ndarray, edges: tuple[np.ndarray, ...], method: str, periodic: bool, *, batch: int = _BATCH
) -> _Pairs:
    """Adjoint weights for deposition and sampling, coordinates already in bounds."""
    if method not in ("ngp", "cic"):
        raise ValueError("Grid method must be 'ngp' or 'cic'.")
    strides = tuple(len(edge) - 1 for edge in edges)
    for start in range(0, len(points), batch):
        rows = np.arange(start, min(start + batch, len(points)))
        choices: list[tuple[tuple[np.ndarray, np.ndarray], ...]] = []
        for coord, edge in zip(points[start : start + batch].T, edges, strict=True):
            size = len(edge) - 1
            if method == "ngp" or size == 1:
                index = np.clip(np.searchsorted(edge, coord, side="right") - 1, 0, size - 1)
                choices.append(((index, np.ones(len(rows))),))
                continue
            centre = (edge[:-1] + edge[1:]) / 2
            length = edge[-1] - edge[0]
            extended = np.r_[centre[-1] - length, centre, centre[0] + length]
            i = np.searchsorted(extended, coord, side="right") - 1
            frac = (coord - extended[i]) / (extended[i + 1] - extended[i])
            if not periodic:
                frac = np.where(i == 0, 1.0, np.where(i == size, 0.0, frac))
            choices.append((((i - 1) % size, 1 - frac), (i % size, frac)))
        for corner in product(*choices):
            vertices, coefficients = zip(*corner, strict=True)
            weights = np.prod(coefficients, axis=0)
            use = weights > 0
            if use.any():
                yield rows[use], np.asarray(np.ravel_multi_index(vertices, strides))[use], weights[use]


def _kernel_pairs(pos: np.ndarray, h: np.ndarray, targets: np.ndarray, box: Any, *, batch: int = _BATCH) -> _Pairs:
    """Find complete particle supports, bounding the number of live neighbour pairs."""
    from pynbody.sph.kernels import CubicSplineKernel
    from scipy.spatial import cKDTree

    if not len(pos) or not len(targets):
        return
    if box is not None:
        pos = (pos % box) % box
        targets = (targets % box) % box
    tree = cKDTree(targets, boxsize=box)
    counts = tree.query_ball_point(pos, 2 * h, return_length=True)
    active = np.flatnonzero(counts)
    sizes = counts[active]
    cumulative = np.cumsum(sizes)
    kernel = CubicSplineKernel()
    projected = kernel.projection() if pos.shape[1] == 2 else None
    first = 0
    while first < len(active):
        limit = cumulative[first] - sizes[first] + batch
        last = max(first + 1, int(np.searchsorted(cumulative, limit, side="right")))
        source = active[first:last]
        row = np.repeat(source, sizes[first:last])
        dest = np.concatenate(tree.query_ball_point(pos[source], 2 * h[source])).astype(np.intp, copy=False)
        delta = pos[row] - targets[dest]
        if box is not None:
            delta -= box * np.rint(delta / box)
        d = np.linalg.norm(delta, axis=1)
        if projected is None:
            w = kernel.value(d / h[row], 1.0) / h[row] ** 3
        else:
            w = kernel_weights(d, h[row], projected)
        keep = w > 0
        yield row[keep], dest[keep], w[keep]
        first = last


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


def _scale(values: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return values * weight.reshape((-1,) + (1,) * (values.ndim - 1))


def _accumulate(
    values: np.ndarray,
    pairs: _Pairs,
    n: int,
    weights: np.ndarray | None,
    *,
    initial: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    total, norm = initial if initial is not None else (np.zeros((n, *values.shape[1:])), np.zeros(n))
    for row, cell, fraction in pairs:
        factor = fraction if weights is None else fraction * weights[row]
        np.add.at(total, cell, _scale(values[row], factor))
        np.add.at(norm, cell, factor)
    if not np.isfinite(total).all() or not np.isfinite(norm).all():
        raise ValueError("Field sums must be finite.")
    return total, norm


def _mean(total: np.ndarray, norm: np.ndarray) -> np.ndarray:
    den = norm.reshape((-1,) + (1,) * (total.ndim - 1))
    return np.divide(total, den, out=np.full_like(total, np.nan), where=den > 0)


def _native_deposition() -> Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray] | None] | None:
    try:
        from pynbodyext import _native
    except ImportError:
        return None
    return getattr(_native, "sph_deposit", None)


def _supports_single() -> bool:
    try:
        from pynbodyext import _native
    except ImportError:
        return False
    return getattr(_native, "sph_deposit_float32", False)


def _positions(
    columns: tuple[np.ndarray, ...], selection: np.ndarray | slice, edges: tuple[np.ndarray, ...], periodic: bool
) -> np.ndarray:
    # Convert only the required CIC rows, before wrapping or interpolation.
    points = np.stack([col[selection] for col in columns], axis=1, dtype=float)
    if periodic:
        for col, edge in zip(points.T, edges, strict=True):
            col[:] = (col - edge[0]) % (edge[-1] - edge[0]) + edge[0]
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
    bins: BinNDResult,
    *,
    field: str,
    method: str,
    weight_field: str | None,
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
    borrow_single = method == "sph" and _supports_single()
    values, unit = _read(sim, field, field_units, readonly=True, borrow_single=borrow_single)
    if scalar_only and values.ndim != 1:
        raise ValueError("Deposit queries require a scalar field. Use ParticleDeposit for vectors.")
    weights = None
    if weight_field is not None:
        weights, wunit = _read(sim, weight_field, None, readonly=True, borrow_single=borrow_single)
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
