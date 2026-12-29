"""Reflection estimators in circularity and binding energy."""

from typing import Any

import numpy as np

from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units


def _valleys(energy: np.ndarray, upper: float, n: int, previous: np.ndarray | None) -> np.ndarray:
    counts, edges = np.histogram(energy, bins=n, range=(energy.min(), upper))
    middle = counts[2:-2]
    left, right = counts[1:-3], counts[3:-1]
    enough = counts[::-1].cumsum()[::-1][3:-1] > max(1000, 0.01 * len(energy))
    trough = (middle <= left) & (middle <= right) & ((middle < left) | (middle < right))
    trough &= (middle < counts[:-4]) & (middle < counts[4:]) & enough
    centers = 0.5 * (edges[2:-3] + edges[3:-2])
    candidates = centers[trough]
    if previous is not None:
        distance = np.abs(candidates[:, None] - previous)
        candidates = candidates[(distance < 3 * (edges[1] - edges[0])).any(axis=1)]
    return candidates


def _split(energy: np.ndarray) -> tuple[float | None, tuple[tuple[float, int, np.ndarray], ...]]:
    """Track minima across resolutions using the count and locality tests of Zana et al."""
    trace = []
    cap = int(np.clip(np.sqrt(len(energy)) / 2, 80, 400))
    for percentile in (90.0, 100.0):
        high = float(np.percentile(energy, percentile))
        if not high > energy.min():
            continue
        bins = 25
        candidates = _valleys(energy, high, bins, None)
        trace.append((percentile, bins, candidates))
        if not candidates.size:
            continue
        while bins < cap:
            bins = min(bins * 2, cap)
            refined = _valleys(energy, high, bins, candidates)
            trace.append((percentile, bins, refined))
            if not refined.size:
                return None, tuple(trace)
            candidates = refined
            if len(candidates) == 1:
                break
        return float(candidates.min()), tuple(trace)
    return None, tuple(trace)


def histogram_options(method: str, **options: Any) -> dict[str, Any]:
    """Set the number of bins over both signs and optional energy settings."""
    bins = as_integer(options.pop("circularity_bins", 100), "circularity_bins", 2)
    if bins % 2:
        raise ValueError("Use an even number of circularity_bins for reflection.")
    settings: dict[str, Any] = {"circularity_bins": bins}
    if method == "jehistogram":
        settings["energy_bins"] = as_integer(options.pop("energy_bins", 20), "energy_bins")
    if method == "zana":
        cut = options.pop("energy_cut", None)
        if cut is not None:
            cut = scalar_in_units(cut, None, "energy_cut")
            if cut >= 0:
                raise ValueError("energy_cut must be a negative normalized energy.")
        settings["energy_cut"] = cut
        settings["disk_cut"] = disk_cut(options.pop("disk_cut", 0.7))
    if options:
        raise ValueError(f"Unsupported {method} options: {sorted(options)}")
    return settings


def disk_cut(value: Any) -> float:
    """Require a positive, dimensionless threshold."""
    result = scalar_in_units(value, None, "disk_cut")
    if not 0 < result <= 1:
        raise ValueError("disk_cut must be in (0, 1].")
    return result


def _bin(values: np.ndarray, count: int) -> np.ndarray:
    # Include exactly one in the last bin. Keep genuinely exterior values distinct.
    return np.where(values > 1.0, count, np.minimum(values * count, count - 1)).astype(np.int64)


def _draw(group: np.ndarray, positive: np.ndarray, weight: np.ndarray, fraction: np.ndarray, seed: int) -> np.ndarray:
    """Seeded draws with exact equal-weight quotas and mass quotas in expectation.

    Place weight intervals in random order on each group's unit circle. Draw
    those midpoints in a randomly rotated arc of the prescribed length. With
    equal weights an integer quota contains exactly that many midpoints.
    """
    rng = np.random.default_rng(seed)
    rows = rng.permutation(np.flatnonzero(positive))
    order = rows[np.argsort(group[rows], kind="stable")]
    chosen = ~positive.copy()
    if not len(order):
        return chosen
    starts = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1]
    for block in np.split(order, starts[1:]):
        quota = fraction[group[block[0]]]
        if 0 < quota < 1:
            w = weight[block]
            mid = (w.cumsum() - 0.5 * w) / w.sum()
            chosen[block] = np.remainder(mid - rng.random(), 1.0) < quota
        else:
            chosen[block] = quota >= 1
    return chosen


def reflect(
    method: str, x: np.ndarray, weight: np.ndarray, seed: int, settings: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Mirror negative-circularity populations and split the prograde residual."""
    eps, energy = x[:, 0], x[:, 2]
    half = settings["circularity_bins"] // 2
    key = _bin(np.abs(eps), half)
    model: dict[str, Any] = {}
    cold = np.zeros(len(x), dtype=bool)
    outer = np.zeros(len(x), dtype=bool)
    if method == "jehistogram":
        key += (half + 1) * _bin(-energy, settings["energy_bins"])
    if method == "zana":
        cut = settings["energy_cut"]
        if cut is None:
            cut, model["energy_search"] = _split(energy)
        model["energy_cut"] = cut
        if cut is not None:
            outer = energy > cut
        key += (half + 1) * outer
        cold = eps > settings["disk_cut"]

    cells, group = np.unique(key, return_inverse=True)
    neg = np.bincount(group, weight * (eps < 0), minlength=len(cells))
    pos = np.bincount(group, weight * (eps > 0), minlength=len(cells))
    fraction = np.minimum(1.0, np.divide(neg, pos, out=np.zeros_like(neg), where=pos > 0))
    spheroid = np.where(eps > 0, fraction[group], 1.0)
    drawn = _draw(group, eps > 0, weight, fraction, seed)
    model.update(
        cells=cells,
        prograde_weight=pos,
        retrograde_weight=neg,
        mirror_fraction=fraction,
        unmatched_weight=float(np.maximum(neg - pos, 0).sum()),
    )
    if method == "zana":
        # bulge, halo, thin disk, pseudo-bulge, thick disk
        hot_label = outer.astype(int)
        cool_label = np.where(cold, 2, np.where(outer, 4, 3))
        p = np.zeros((len(x), 5))
        rows = np.arange(len(x))
        p[rows, hot_label] = spheroid
        p[rows, cool_label] = 1.0 - spheroid
        return p, np.where(drawn, hot_label, cool_label), model
    return np.column_stack((spheroid, 1.0 - spheroid)), (~drawn).astype(int), model
