"""Reduce ordinary scalar projections on an existing batch of ordered ray segments."""

from collections.abc import Mapping, Sequence  # noqa: TC003 - runtime annotations

import numpy as np

from . import transfer

_Spec = tuple[str, str, str, str | None]
_Column = tuple[str, np.ndarray, np.ndarray | None]


def _vector(values: np.ndarray) -> np.ndarray:
    """Retain native floating-point views, including noncontiguous field components."""
    a = np.asarray(values)
    if a.ndim != 1 or a.dtype.kind not in "iuf":
        raise ValueError("Supply a one-dimensional real vector.")
    if a.dtype in (np.float32, np.float64) and a.flags.aligned:
        return a
    return np.require(a, dtype=float, requirements="A")


def _terms(column: _Column, lengths: np.ndarray, cartesian: bool) -> tuple[np.ndarray, np.ndarray]:
    """Compute the numerator samples and their own valid path measures."""
    _, x, weight = column
    finite = np.isfinite(x)
    path = np.where(finite, lengths, 0.0)
    if weight is not None:
        path *= np.where(np.isfinite(weight) & (weight > 0), weight, 0.0)
        if cartesian:
            path[~np.isfinite(path)] = 0
    return path * np.where(finite, x, 0.0), path


def _reference_ray(column: _Column, lengths: np.ndarray, distance: float, cartesian: bool) -> float:
    """Replay a cancelling or overflowing sum using the original projection's NumPy order."""
    mode, x, weight = column
    if mode == "coverage":
        fraction = lengths[np.isfinite(x)].sum() / distance
        return float(fraction if cartesian else np.clip(fraction, 0, 1))
    if cartesian:
        finite = np.isfinite(x)
        values, path = x[finite].astype(float, copy=False), lengths[finite]
        if mode == "integral":
            return float(path @ values) if values.size else np.nan
        if weight is not None:
            path *= weight[finite]
        valid = (path > 0) & np.isfinite(path)
        return float(np.average(values[valid], weights=path[valid])) if valid.any() else np.nan
    num, path = _terms(column, lengths, cartesian)
    total = np.add.reduceat(path, [0])[0]
    if not total > 0:
        return np.nan
    integral = np.add.reduceat(num, [0])[0]
    return float(integral if mode == "integral" else integral / total)


def _numpy_batch(
    columns: tuple[_Column, ...], lengths: np.ndarray, offsets: np.ndarray, distances: np.ndarray, cartesian: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Group adjacent samples independently for every nonempty ray."""
    if (
        len(offsets) != len(distances) + 1
        or offsets[0] != 0
        or offsets[-1] != len(lengths)
        or np.any(offsets[1:] < offsets[:-1])
        or not all(np.all(np.isfinite(a) & (a > 0)) for a in (lengths, distances))
    ):
        raise ValueError("Supply valid segment offsets and positive finite ray and segment lengths.")
    output = np.full((len(columns), len(distances)), np.nan)
    replay = np.zeros_like(output, dtype=bool)
    active = offsets[1:] > offsets[:-1]
    indices = offsets[:-1][active]
    for i, column in enumerate(columns):
        mode, values, weight = column
        if mode not in ("mean", "coverage", "integral") or (weight is not None and mode != "mean"):
            raise ValueError("Only means accept a weight. Choose integral, coverage or mean.")
        if mode == "coverage":
            output[i].fill(0.0)
            path = np.where(np.isfinite(values), lengths, 0.0)
            fraction = np.add.reduceat(path, indices) / distances[active]
            output[i, active] = fraction if cartesian else np.clip(fraction, 0.0, 1.0)
            continue
        terms, path = _terms(column, lengths, cartesian)
        total = np.add.reduceat(path, indices)
        integral = np.add.reduceat(terms, indices)
        if cartesian:
            magnitude = np.add.reduceat(np.abs(terms), indices)
            replay[i, active] = (np.abs(integral) < 1e-3 * magnitude) | ~np.isfinite(integral) | ~np.isfinite(total)
        if mode == "mean":
            np.divide(integral, total, out=integral, where=total > 0)
        output[i, active] = np.where(total > 0, integral, np.nan)
    return output, replay


def reduce_projections(
    samples: Mapping[str, np.ndarray],
    specs: Sequence[_Spec],
    lengths: np.ndarray,
    offsets: np.ndarray,
    distances: np.ndarray,
    *,
    cartesian: bool,
) -> np.ndarray:
    """Return one row per requested map and one column per ray, without retracing cells."""
    if not specs:
        return np.empty((0, len(distances)))
    if np.asarray(offsets).dtype.kind not in "iu":
        raise ValueError("Expected integer offsets.")
    names = {key for _, _, field, weight in specs for key in (field, weight) if key is not None}
    fields = {key: _vector(samples[key]) for key in names}
    lengths = np.require(lengths, dtype=float, requirements="A")
    distances = np.require(distances, dtype=float, requirements="A")
    offsets = np.require(offsets, dtype=np.intp, requirements="A")
    if any(a.ndim != 1 for a in (lengths, offsets, distances)) or any(
        a.shape != lengths.shape for a in fields.values()
    ):
        raise ValueError("Expected matching one-dimensional sample and segment vectors.")
    columns = tuple(
        (mode, fields[field], None if weight is None else fields[weight]) for _, mode, field, weight in specs
    )
    kernel = transfer._volume_kernel("observation_moments")
    reduce = _numpy_batch if kernel is None else kernel
    output, replay = reduce(columns, lengths, offsets, distances, cartesian)
    for i, r in zip(*np.nonzero(replay), strict=True):
        mode, values, weights = columns[i]
        row = slice(offsets[r], offsets[r + 1])
        part = (mode, values[row], None if weights is None else weights[row])
        output[i, r] = _reference_ray(part, lengths[row], distances[r], cartesian)
    return output
