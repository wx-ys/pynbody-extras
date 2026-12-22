"""Local linear fields on Voronoi generators and their exact scalar path moments."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import lengths_in_kpc
from pynbodyext.util.voronoi import VoronoiIndex

from . import transfer


def _relative(delta: np.ndarray, side: np.ndarray | None) -> np.ndarray:
    if side is not None:
        # The half-open interval [-L/2, L/2) gives the same answer on
        # a shared face after translation by any integer number of boxes.
        delta -= np.floor(delta / side + 0.5) * side
    return delta


@dataclass(frozen=True, slots=True)
class LinearField:
    """Derivatives in column units per kpc, offsets in kpc, optional local extrema."""

    gradient: np.ndarray
    offset: np.ndarray | None
    bounds: np.ndarray | None

    def _buffers(self) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        return self.gradient, self.offset, self.bounds

    def _raw(self, index: VoronoiIndex, values: np.ndarray, ids: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        # Move each reference with its generator image. Wrapping a point
        # relative to the reference itself could split the cell at a seam.
        delta = _relative(xyz - index.sites[ids], index.side)
        if self.offset is not None:
            delta -= self.offset[ids]
        result = values + np.einsum("ij,ij->i", self.gradient[ids], delta)
        if np.any(np.isfinite(values) & ~np.isfinite(result)):
            raise ValueError("Unresolved linear reconstruction. Recenter or rescale the field.")
        return result

    def sample(self, index: VoronoiIndex, values: np.ndarray, ids: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        """Evaluate local fields at ordered positions in physical kpc."""
        kernel = transfer._volume_kernel("gradient_sample")
        if kernel is not None:
            native = kernel(index.sites, index.side, ids, xyz, values, self._buffers())
            if native is not None:
                return native
        result = self._raw(index, values, ids, xyz)
        if self.bounds is None:
            return result
        low, high = self.bounds[ids].T
        return np.clip(result, low, high)


def _supplied(data: Any, field: SimArray) -> np.ndarray:
    if np.ma.is_masked(data):
        raise ValueError("Supply unmasked gradients.")
    if np.ma.isMaskedArray(data):
        data = data.data
    if units.has_unit(data):
        try:
            data = data.in_units(field.units / units.kpc)
        except units.UnitsException as exc:
            raise ValueError("Gradient units must match the field per unit length.") from exc
    raw = np.asarray(data)
    if raw.shape != (len(field), 3) or raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError("Supply three finite real gradient components per generator.")
    return raw.astype(float, copy=True)


def _fit(delta: np.ndarray, nearby: np.ndarray, center: np.ndarray) -> np.ndarray:
    # Normalize each equation by its baseline length. A pseudoinverse leaves
    # unresolved components at zero for isolated or lower-dimensional samples.
    length = np.linalg.norm(delta, axis=2)
    valid = (length > 0) & np.isfinite(nearby) & np.isfinite(center)
    inverse = np.divide(1.0, length, out=np.zeros_like(length), where=valid)
    design = delta * inverse[..., None]
    rhs = np.subtract(nearby, center, out=np.zeros_like(nearby), where=valid) * inverse
    result = np.einsum("nij,nj->ni", np.linalg.pinv(design, rcond=1e-8), rhs)
    if not np.isfinite(result).all():
        raise ValueError("Unresolved fitted gradients. Rescale the field or geometry.")
    return result


def _limit_slope(gradient: np.ndarray, bounds: np.ndarray, radius: np.ndarray, center: np.ndarray) -> None:
    """Bound slopes over a ball about the reference point, flattening local extrema.

    A distant bright neighbour can otherwise dominate the fit in a diffuse
    cell even after clipping to the full range of neighbour values.
    """
    finite = np.isfinite(center[:, 0])
    value = np.where(finite, center[:, 0], 0.0)
    lo, hi = np.where(finite[:, None], bounds, 0.0).T
    change = np.minimum(value - lo, hi - value)
    excursion = np.linalg.norm(gradient, axis=1) * radius
    scale = np.divide(change, excursion, out=np.ones_like(change), where=excursion > change)
    gradient *= scale[:, None]
    # The far side of a boundary cell may extend beyond the fitted region.
    bounds[:, 0] = np.maximum(lo, value - change)
    bounds[:, 1] = np.minimum(hi, value + change)


def _reconstruct(
    index: VoronoiIndex,
    columns: Mapping[str, SimArray],
    fields: tuple[str, ...],
    gradients: Mapping[str, Any] | None,
    reference_points: Any,
    neighbors: int,
    limit: bool,
    cell_radii: np.ndarray | None = None,
) -> dict[str, LinearField]:
    supplied = {} if gradients is None else gradients
    if not isinstance(supplied, Mapping):
        raise TypeError("Supply a mapping of field names to gradient arrays.")
    names = (*fields, *supplied)
    if not names or len(set(names)) != len(names):
        raise ValueError("Specify at least one field and use each field once.")
    if isinstance(neighbors, bool) or not isinstance(neighbors, (int, np.integer)) or neighbors < 1:
        raise ValueError("neighbors must be a positive integer.")
    if not isinstance(limit, bool):
        raise TypeError("limit must be a Boolean.")
    sites = index.sites
    offset = None
    if reference_points is not None:
        refs = lengths_in_kpc(reference_points)
        if refs.shape != sites.shape:
            raise ValueError("Supply one xyz reference position per generator.")
        offset = _relative(refs - sites, index.side)

    models = {}
    for name in names:
        field = columns[name]
        gradient = _supplied(supplied[name], field) if name in supplied else np.empty_like(sites)
        models[name] = LinearField(gradient, offset, np.empty((len(sites), 2)) if limit else None)
    if not fields and not limit:
        return models

    # Query once per batch for all requested columns. Include the central
    # site for extrema and ignore its zero baseline in the fit.
    count = min(len(sites), int(neighbors) + 1)
    batch = max(1, 65536 // count)
    for first in range(0, len(sites), batch):
        block = slice(first, first + batch)
        _, ids = index.tree.query(sites[block], k=np.arange(1, count + 1))
        if np.any(ids >= len(sites)):
            raise ValueError("Unresolved neighbor distances. Recenter or rescale the geometry.")
        delta = _relative(sites[ids] - sites[block, None], index.side)
        if offset is not None:
            delta += offset[ids] - offset[block, None]
        for name, model in models.items():
            values = np.asarray(columns[name])
            central, nearby = values[block, None], values[ids]
            if name in fields:
                model.gradient[block] = _fit(delta, nearby, central)
            if model.bounds is not None:
                local = np.where(np.isfinite(nearby), nearby, central)
                model.bounds[block, 0] = local.min(axis=1)
                model.bounds[block, 1] = local.max(axis=1)
                if cell_radii is not None:
                    # One slope for the entire polyhedron, including for
                    # supplied derivatives. Clipping would change its mean.
                    _limit_slope(model.gradient[block], model.bounds[block], cell_radii[block], central)
                elif name in fields:
                    radius = np.where(np.isfinite(nearby), np.linalg.norm(delta, axis=2), 0.0).max(axis=1)
                    _limit_slope(model.gradient[block], model.bounds[block], radius, central)
    if cell_radii is not None:
        return {name: LinearField(model.gradient, offset, None) for name, model in models.items()}
    return models


def _midpoints(
    start: np.ndarray, end: np.ndarray, lengths: np.ndarray, offsets: np.ndarray, *, directions: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return physical midpoints and optionally retain the unit directions."""
    kernel = transfer._volume_kernel("volume_midpoints")
    if kernel is not None:
        result = kernel(start, end, lengths, offsets, directions)
        if result is not None:
            mid, direction = result
            return mid, direction
    counts = np.diff(offsets)
    delta = end - start
    direction = np.repeat(delta / np.linalg.norm(delta, axis=1)[:, None], counts, axis=0)
    depth = np.empty_like(lengths, dtype=float)
    # Accumulate independently to avoid cancellation between different rays.
    for a, b in zip(offsets[:-1], offsets[1:], strict=True):
        np.cumsum(lengths[a:b], dtype=float, out=depth[a:b])
    depth -= lengths * 0.5
    mid = np.repeat(start, counts, axis=0) + depth[:, None] * direction
    return mid, direction if directions else np.empty((0, 3))


@dataclass(frozen=True, slots=True)
class _Profile:
    """Clamped affine response on a chord parameterized from -1 to +1."""

    center: np.ndarray
    change: np.ndarray | None
    low: np.ndarray | None
    high: np.ndarray | None

    def evaluate(self, t: Any) -> np.ndarray:
        result = self.center if self.change is None else self.center + self.change * t
        return result if self.low is None else np.clip(result, self.low, self.high)

    def crossings(self) -> list[np.ndarray]:
        points = []
        if self.change is not None:
            for bound in (self.low, self.high):
                if bound is not None:
                    t = np.divide(
                        bound - self.center, self.change, out=np.ones_like(self.center), where=self.change != 0
                    )
                    points.append(np.clip(t, -1.0, 1.0))
        return points


def _moments(
    index: VoronoiIndex,
    ids: np.ndarray,
    mid: np.ndarray,
    direction: np.ndarray,
    lengths: np.ndarray,
    sample: np.ndarray,
    model: LinearField | None,
    weights: np.ndarray | None,
    weight_model: LinearField | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate a clamped affine field multiplied by the positive part of its weight."""
    kernel = transfer._volume_kernel("gradient_moments")
    if kernel is not None:
        result = kernel(
            index.sites,
            index.side,
            ids,
            mid,
            direction,
            lengths,
            sample,
            None if model is None else model._buffers(),
            weights,
            None if weight_model is None else weight_model._buffers(),
        )
        if result is not None:
            numerator, path = result
            return numerator, path

    def profile(data: np.ndarray, fit: LinearField | None, positive: bool) -> _Profile:
        change = low = high = None
        base = np.where(np.isfinite(data), data, 0.0)
        if fit is not None:
            base = fit._raw(index, base, ids, mid)
            change = np.einsum("ij,ij->i", fit.gradient[ids], direction) * (0.5 * lengths)
            if fit.bounds is not None:
                low, high = fit.bounds[ids].T
                low = np.where(np.isfinite(data), low, 0.0)
                high = np.where(np.isfinite(data), high, 0.0)
        if positive:
            low = np.zeros_like(data) if low is None else np.maximum(low, 0.0)
            if high is not None:
                high = np.maximum(high, 0.0)
        return _Profile(base, change, low, high)

    valid = np.isfinite(sample)
    if weights is not None:
        valid &= np.isfinite(weights)
    span = np.where(valid, lengths, 0.0)
    f = profile(sample, model, False)
    if weights is None and f.low is None:
        return f.center * span, span
    w = profile(np.ones_like(sample) if weights is None else weights, weight_model, True)
    cuts = f.crossings() + w.crossings()
    points = list(np.sort(cuts, axis=0)) if cuts else []
    total, integral = np.zeros_like(span), np.zeros_like(span)
    left = -np.ones_like(span)
    f0, w0 = f.evaluate(left), w.evaluate(left)
    # Between any two adjacent cuts both factors are affine. Integrate
    # their product exactly from its endpoint values, including the cross term.
    for right in [*points, np.ones_like(span)]:
        f1, w1 = f.evaluate(right), w.evaluate(right)
        width = (right - left) * (0.5 * span)
        total += width * (w0 + w1) / 2
        integral += width * (f0 * (2 * w0 + w1) + f1 * (w0 + 2 * w1)) / 6
        left, f0, w0 = right, f1, w1
    return integral, total
