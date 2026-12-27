"""Entropy-guided local metrics, compact six-dimensional kernels and positive upper-tail sums."""

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from pynbodyext.kernels._orbit_units import SPEED, physical
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

DENSITY = "Msol kpc^-3 km^-3 s^3"
VOLUME = "kpc^3 km^3 s^-3"
_BALL = np.pi**3 / 6


def settings(k: Any, metric: Any, kernel: str, leaf_size: Any, batch_size: Any, workers: Any) -> tuple[Any, ...]:
    """Normalize both replayable settings and direct array requests."""
    k = as_integer(k, "k", 2)
    if isinstance(metric, str):
        if metric not in ("adaptive", "block", "global"):
            raise ValueError("metric must be adaptive, block, global or a (length, speed) pair.")
    elif isinstance(metric, (tuple, list)) and len(metric) == 2:
        metric = (scalar_in_units(metric[0], "kpc", "length"), scalar_in_units(metric[1], SPEED, "speed"))
        if min(metric) <= 0:
            raise ValueError("Both metric scales must be positive.")
    else:
        raise ValueError("Invalid metric. Supply a name or a (length, speed) pair.")
    if not isinstance(kernel, str) or kernel not in ("epanechnikov", "tophat"):
        raise ValueError("kernel must be epanechnikov or tophat.")
    return (
        k,
        metric,
        kernel,
        as_integer(leaf_size, "leaf_size", 16),
        as_integer(batch_size, "batch_size"),
        as_integer(workers, "workers"),
    )


def masses(value: Any, n: int, context: dict[str, float] | None = None) -> np.ndarray:
    """A tracer must have positive mass to define its phase volume."""
    mass = physical(value, "Msol", "mass", context)
    if mass.shape != (n,) or (mass <= 0).any() or not np.isfinite(mass.sum()):
        raise ValueError("Expected one positive mass per particle with finite total mass.")
    return mass


def _entropy(points: np.ndarray, bins: int) -> float:
    """Compare 3-D count entropies on equal grids, omitting the common log(n)."""
    span = np.ptp(points, axis=0)
    cells = (points - points.min(axis=0)) * (bins / np.where(span > 0, span, 1.0))
    i, j, k = np.minimum(cells.astype(np.intp), bins - 1).T
    counts = np.bincount((i * bins + j) * bins + k)
    used = counts[counts > 0]
    return -float(np.dot(used, np.log(used))) / len(points)


def _split(points: np.ndarray) -> tuple[int, float] | None:
    """Bisect the most structured subspace along its widest nonconstant coordinate."""
    bins = max(2, round(len(points) ** (1 / 3)))
    first = 0 if _entropy(points[:, :3], bins) <= _entropy(points[:, 3:], bins) else 3
    for start in (first, 3 - first):
        axis = start + int(np.argmax(np.ptp(points[:, start : start + 3], axis=0)))
        values = points[:, axis]
        mid = len(values) // 2
        ordered = np.partition(values, (mid - 1, mid))
        low, high = ordered[mid - 1 : mid + 1]
        if low == high:
            # Keep identical coordinates on one side, including probe queries.
            left = values[values < low]
            right = values[values > high]
            if max(len(left), len(right)) < len(values) // 4:
                continue
            if len(left) >= len(right):
                low = left.max()
            else:
                high = right.min()
        cut = low + (high - low) * 0.5
        return axis, float(low if cut == high else cut)
    return None


def _metrics(points: np.ndarray, probes: np.ndarray, metric: Any, leaf_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return one covariance per populated query cell and a cell index per query."""
    if metric not in ("adaptive", "block"):
        return np.eye(6)[None], np.zeros(len(probes), dtype=np.intp)
    stack = [(np.arange(len(points)), np.arange(len(probes)))]
    covariances: list[np.ndarray] = []
    labels = np.empty(len(probes), dtype=np.intp)
    while stack:
        rows, targets = stack.pop()
        part = points[rows]
        if len(part) > leaf_size and (split := _split(part)) is not None:
            axis, cut = split
            left = part[:, axis] <= cut
            hits = probes[targets, axis] <= cut
            if hits.any():
                stack.append((rows[left], targets[hits]))
            if not hits.all():
                stack.append((rows[~left], targets[~hits]))
            continue

        # Shift the private row gather before summing. Even repeated copies of
        # 0.1 can acquire apparent scatter through roundoff in an ordinary mean.
        part -= part[0]
        part -= part.mean(axis=0)
        cov = part.T @ part / len(part)
        variance = np.diag(cov).reshape(2, 3).mean(axis=1)
        # Regularize in units of each physical subspace, preserving the local
        # position/velocity ratio. A collapsed block uses the global scale.
        block = np.diag(np.repeat(np.where(variance > 0, variance, 1.0), 3))
        labels[targets] = len(covariances)
        covariances.append(0.95 * cov + 0.05 * block if metric == "adaptive" else block)
    return np.array(covariances), labels


def _neighbours(
    points: np.ndarray,
    probes: np.ndarray,
    same: bool,
    transform: np.ndarray,
    labels: np.ndarray,
    k: int,
    batch_size: int,
    workers: int,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Perform exact queries in each local coordinate system, including other cells."""
    from pynbodyext.util import deps

    # Group adjacent probes under the same metric. Output scatter restores
    # caller order. Bound temporary pair arrays even for very large ranks.
    order = np.argsort(labels, kind="stable")
    batch_size = min(batch_size, max(1, 2**20 // k))
    workers = min(workers, os.cpu_count() or 1, batch_size)
    native = deps._native_symbol("_PhaseSpaceTree")
    if native is not None and len(transform) > 1:
        tree = native(points, transform)
        for start in range(0, len(probes), batch_size):
            rows = order[start : start + batch_size]
            d2, ids = tree.query(probes[rows], rows if same else None, labels[rows], k, workers)
            yield rows, d2, ids
        return

    groups = np.split(order, np.cumsum(np.bincount(labels))[:-1])
    for matrix, group in zip(transform, groups, strict=True):
        # Independent reference for the variable-metric search.
        index = cKDTree(points @ matrix.T)
        for start in range(0, len(group), batch_size):
            rows = group[start : start + batch_size]
            dist, ids = index.query(probes[rows] @ matrix.T, k=k + int(same), workers=min(len(rows), workers))
            if same:
                # Zero separation alone does not identify the source particle.
                keep = ids != rows[:, None]
                keep[keep.all(axis=1), -1] = False
                ids = ids[keep].reshape(len(rows), k)
                dist = dist[keep].reshape(len(rows), k)
            yield rows, dist**2, ids


def estimate(
    xv: np.ndarray,
    mass: np.ndarray,
    query: np.ndarray | None,
    k: int,
    metric: Any,
    kernel: str,
    leaf_size: int,
    batch_size: int,
    workers: int,
) -> dict[str, np.ndarray]:
    """Evaluate mass-weighted kernels, retaining physical bandwidths and support."""
    same = query is None
    size = len(xv) if query is None else len(query)
    out = {
        key: np.full(size, np.nan)
        for key in ("f", "support_volume", "neff", "position_width", "velocity_width", "axis_ratio")
    }
    if not size or len(xv) < k + int(same):
        return out
    # Centre relative to an observed point to preserve cold subspaces.
    anchor = xv[0]
    points = xv - anchor
    offset = points.mean(axis=0)
    points -= offset
    if isinstance(metric, str):
        scales = np.sqrt(np.mean(np.square(points).reshape(-1, 2, 3), axis=(0, 2)))
        if np.any(scales == 0):
            return out
    else:
        scales = np.array(metric)
    scale = np.repeat(scales, 3)
    points /= scale
    probes = points if query is None else (query - anchor - offset) / scale
    if not np.isfinite(points).all() or not np.isfinite(probes).all():
        raise ValueError("Coordinates overflowed the chosen metric.")
    cov, labels = _metrics(points, probes, metric, leaf_size)
    factor = np.linalg.cholesky(cov)
    transform = np.tril(np.linalg.inv(factor))
    sigma = np.sqrt(np.diagonal(cov, axis1=1, axis2=2).reshape(-1, 2, 3).mean(axis=2))
    jacobian = np.prod(np.diagonal(factor, axis1=1, axis2=2) * scale, axis=1)
    within = np.repeat(sigma, 3, axis=1)
    eig = np.linalg.eigvalsh(cov / within[:, :, None] / within[:, None, :])
    out["axis_ratio"][:] = np.sqrt(eig[:, -1] / eig[:, 0])[labels]

    for rows, d2, ids in _neighbours(points, probes, same, transform, labels, k, batch_size, workers):
        h2 = d2[:, -1]
        if not np.isfinite(h2).all():
            raise ValueError("Neighbour distance outside floating-point range.")
        cell = labels[rows]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            volume = _BALL * h2**3 * jacobian[cell]
            widths = np.sqrt(h2)[:, None] * sigma[cell] * scales
            if kernel == "epanechnikov":
                weights = np.maximum(1.0 - d2 / h2[:, None], 0.0)
            else:
                weights = (d2 < h2[:, None]).astype(float)
            weighted = weights * mass[ids]
            total = weighted.sum(axis=1)
            density = (total / volume) * (4 if kernel == "epanechnikov" else 1)
            normalized = weighted / total[:, None]
            neff = 1.0 / np.einsum("ij,ij->i", normalized, normalized)
        good = np.isfinite(density) & (density > 0) & np.isfinite(neff)
        valid = rows[good]
        out["f"][valid] = density[good]
        out["support_volume"][valid] = volume[good]
        out["neff"][valid] = neff[good]
        out["position_width"][valid], out["velocity_width"][valid] = widths[good].T
    return out


def thresholds(values: Any) -> np.ndarray:
    """Use physical density thresholds in increasing order, including zero when requested."""
    t = physical(values, DENSITY, "thresholds")
    if t.ndim != 1 or not len(t) or t[0] < 0 or (np.diff(t) <= 0).any():
        raise ValueError("thresholds must be a nonempty increasing vector of nonnegative densities.")
    return t


def upper_tails(f: np.ndarray, mass: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Accumulate only positive increments, including the residual within each bin."""
    # Slot j is the interval (t[j], t[j+1]], with an open-ended final slot.
    slots = np.searchsorted(t, f, side="left") - 1
    use = slots >= 0
    slots, f, mass = slots[use], f[use], mass[use]
    count = np.bincount(slots, minlength=len(t))
    # Reduce contiguous groups to avoid updating a single floating-point
    # accumulator once per particle in densely populated bins.
    order = np.argsort(slots, kind="stable")
    occupied = count > 0
    starts = (np.cumsum(count) - count)[occupied]

    def grouped(values: np.ndarray, op: np.ufunc = np.add) -> np.ndarray:
        result = np.zeros(len(t))
        result[occupied] = op.reduceat(values[order], starts)
        return result

    bm = grouped(mass)
    particle_volume = mass / f
    bv = grouped(particle_volume)
    peaks = grouped(particle_volume, np.maximum)
    increments = grouped(mass * ((f - t[slots]) / f))
    volume = np.cumsum(bv[::-1])[::-1]
    if not np.isfinite(volume).all():
        raise ValueError("Estimated phase volume exceeds floating-point range.")
    # A distant tracer can dominate occupied volume even with a well
    # populated kernel. Preserve its share without trimming the integral.
    largest = np.maximum.accumulate(peaks[::-1])[::-1]
    share = np.divide(largest, volume, out=np.full(len(t), np.nan), where=volume > 0)
    increments[:-1] += np.diff(t) * volume[1:]
    counts = np.cumsum(count[::-1])[::-1]
    above = np.cumsum(bm[::-1])[::-1]
    excess = np.cumsum(increments[::-1])[::-1]
    # At very low thresholds a differently rounded sum can otherwise
    # exceed the entire tracer mass by a few ulps.
    total = mass.sum()
    above[counts == len(mass)] = total
    np.minimum(above, total, out=above)
    if t[0] == 0:
        excess[0] = total
    np.minimum(excess, above, out=excess)
    return {
        "count_above": counts,
        "bin_mass": bm[:-1],
        "bin_volume": bv[:-1],
        "mass_above": above,
        "volume_above": volume,
        "max_volume_fraction": share,
        "excess_mass": excess,
    }
