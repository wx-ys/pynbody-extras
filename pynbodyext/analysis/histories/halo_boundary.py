"""Time-local first-apocentre statistics and recent halo mass growth."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.catalogue import column_values, quantity_value
from pynbodyext.kernels.catalogue_groups import group_rows
from pynbodyext.kernels.vectors import direction_grid, nearest_direction, spherical_cell_areas
from pynbodyext.kernels.weighted_quantiles import grouped_percentiles, weighted_percentiles
from pynbodyext.util._integers import as_integer

from .splashback import _CLOCK_RTOL, SplashbackEvents

__all__ = ["SplashbackRadius", "splashback_radius"]


@dataclass(frozen=True, slots=True, eq=False)
class SplashbackRadius:
    """A time-local measurement of physical first-apocentre radii.

    Attributes
    ----------
    snapshot : int
        Target output number.
    time_gyr, dynamical_time_gyr, sigma_gyr : float
        Cosmic age, crossing time and Gaussian kernel width in Gyr.
    percentile : float
        Requested inverse cumulative percentile.
    min_effective, min_time_weight : float
        Applied effective count and temporal weight thresholds.
    resamples, seed : int
        Requested bootstrap count and random seed.
    status, warnings : str and tuple
        Support status and selection or sampling limitations.
    radius, mean : SimArray
        Requested percentile and weighted mean in kpc, NaN for insufficient support.
    ratio : float
        Requested radius divided by the target entry aperture.
    spread, interval, mean_interval : SimArray
        Intrinsic event percentiles 16 and 84, then bootstrap intervals on
        the percentile and mean in kpc. Missing intervals are NaN.
    count, effective_count : int and float
        Number of contributing unique IDs and effective weighted count.
    time_weight, weighted_time_gyr : float
        Sum of Gaussian weights before optional particle weighting and
        combined-weight mean event age in Gyr.
    query_indices, weights : ndarray
        Original contributing rows and their normalized combined weights.
    directions : ndarray
        Supplied unit axes (cells, 3). Empty for a purely spherical summary.
    sector_status : tuple of str
        Per-cell support status, using the same checks as the overall sample.
    sector_count, sector_effective, sector_time_weight : ndarray
        Number of contributing IDs, effective count and Gaussian support by cell.
    solid_angles : SimArray
        Spherical nearest-direction cell areas in sr, NaN for an open grid.
    volume_radius, volume_interval : SimArray
        Volume-equivalent radius and bootstrap interval in kpc for the
        piecewise constant angular map, NaN without full cell support.
    angular_scatter : float
        Solid-angle weighted radial standard deviation divided by angular mean.
    sector_radius, sector_interval : SimArray
        Conditional percentile in kpc per cell and bootstrap limits (cells, 2).
    gamma, growth_status : float and str
        Recent logarithmic mass growth and its independent coverage status.

    See Also
    --------
    splashback_events : Reconstruct the underlying particle events.

    Notes
    -----
    The selected percentile is a convention. Neither the spread of event
    radii nor the spread over directions is a sampling error.

    Examples
    --------
    For preloaded events with well-sampled apocentres near output 50,

    >>> from pynbodyext.properties import splashback_radius
    >>> summary = splashback_radius(events, 50, dynamical_time_gyr=3)
    >>> assert summary.status == "ok" and summary.count > 0
    """

    snapshot: int
    time_gyr: float
    dynamical_time_gyr: float
    sigma_gyr: float
    percentile: float
    min_effective: float
    min_time_weight: float
    resamples: int
    seed: int
    status: str
    warnings: tuple[str, ...]
    radius: SimArray
    mean: SimArray
    ratio: float
    spread: SimArray
    interval: SimArray
    mean_interval: SimArray
    count: int
    effective_count: float
    time_weight: float
    weighted_time_gyr: float
    query_indices: np.ndarray
    weights: np.ndarray
    directions: np.ndarray
    sector_status: tuple[str, ...]
    sector_count: np.ndarray
    sector_effective: np.ndarray
    sector_time_weight: np.ndarray
    solid_angles: SimArray
    volume_radius: SimArray
    volume_interval: SimArray
    angular_scatter: float
    sector_radius: SimArray
    sector_interval: SimArray
    gamma: float
    growth_status: str


def _positive(value: float, unit: str, name: str) -> float:
    result = quantity_value(value, unit, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


def _crossing_time(events: SplashbackEvents, i: int, given: float | None, masses: Mapping[int, float] | None) -> float:
    if given is not None:
        return _positive(given, "Gyr", "dynamical_time_gyr")
    snap = events.snapshots[i]
    if masses is None or snap not in masses:
        raise ValueError("Supply dynamical_time_gyr or the enclosed mass at this snapshot.")
    mass = _positive(masses[snap], "Msol", "masses_msol")
    return float(2 * np.sqrt(events.radius_kpc[i] ** 3 / (units.G.in_units("kpc^3 Msol^-1 Gyr^-2") * mass)))


def _growth(
    events: SplashbackEvents,
    i: int,
    duration: float,
    masses: Mapping[int, float] | None,
    scales: Mapping[int, float] | None,
) -> tuple[float, str]:
    if scales is None:
        return np.nan, "not_requested"
    if masses is None:
        raise ValueError("scale_factors requires masses_msol.")
    times = events.times_gyr
    start = times[i] - duration
    prior = np.flatnonzero(times[:i] <= start + _CLOCK_RTOL * times[i])
    if not len(prior):
        return np.nan, "incomplete_history"
    j = int(prior[-1])
    snaps = events.snapshots[j : i + 1]
    # A spacing break describes the interval *ending* at its flagged
    # output. That output can start a subsequent uninterrupted growth window.
    if events.frame_reasons[j] not in (None, "time_gap", "snapshot_gap"):
        return np.nan, "incomplete_history"
    if any(events.frame_reasons[j + 1 : i + 1]) or any(s not in masses or s not in scales for s in snaps):
        return np.nan, "incomplete_history"
    log_m = np.log([_positive(masses[s], "Msol", "masses_msol") for s in snaps])
    log_a = np.log([_positive(scales[s], "1", "scale_factors") for s in snaps])
    if np.any(np.diff(log_a) <= 0):
        raise ValueError("scale_factors must increase strictly.")
    dt = times[j : i + 1]
    dlog_a = log_a[-1] - np.interp(start, dt, log_a)
    if dlog_a <= 0:
        return np.nan, "incomplete_history"
    return float((log_m[-1] - np.interp(start, dt, log_m)) / dlog_a), "ok"


@dataclass
class _Statistics:
    status: str
    effective: float
    time_weight: float
    point: float
    mean: float
    spread: np.ndarray
    interval: np.ndarray
    mean_interval: np.ndarray
    draws: np.ndarray
    weights: np.ndarray


def _event_weights(factors: np.ndarray, temporal: np.ndarray) -> np.ndarray:
    """Combine within one sample so other cells cannot shift a CDF jump."""
    if not len(factors) or np.all(temporal == temporal[0]):
        return factors
    # Gaussian weights reach exp(-4.5). Shift very small factors by an
    # exact power of two before multiplication. Only a sample spanning
    # the entire exponent range can still underflow at its lightest end.
    limits = np.finfo(float)
    if factors.min() < 100 * limits.tiny:
        shift = min(64, limits.maxexp - int(np.frexp(factors.max())[1]))
        return np.maximum(np.ldexp(factors, shift) * temporal, limits.smallest_subnormal)
    return factors * temporal


def _normalized(weight: np.ndarray) -> np.ndarray:
    """Scale each sample independently for means and effective counts."""
    if not weight.size:
        return weight
    scaled = weight / weight.max(axis=-1, keepdims=True)
    return scaled / scaled.sum(axis=-1, keepdims=True)


def _statistics(
    radii: np.ndarray,
    factors: np.ndarray,
    temporal: np.ndarray,
    percentile: float,
    minimum: float,
    min_time_weight: float,
    resamples: int,
    rng: np.random.Generator,
) -> _Statistics:
    n = len(radii)
    # Keep the original products for CDF inversion. Even a common divisor
    # can move an exactly attained percentile onto the next particle.
    weight = _event_weights(factors, temporal)
    relative = _normalized(weight)
    effective = float(1 / (relative @ relative)) if n else 0.0
    support = float(temporal.sum())
    empty = np.full(2, np.nan)
    weak = effective < minimum * (1 - 1e-12)
    if weak or support < min_time_weight * (1 - 1e-12):
        status = "insufficient_events" if weak else "weak_time_support"
        return _Statistics(
            status, effective, support, np.nan, np.nan, empty, empty.copy(), empty.copy(), np.empty(0), relative
        )
    draws = np.empty((resamples, 2))
    levels = [(q, True) for q in (percentile, 16.0, 84.0)]
    point, lo, hi = grouped_percentiles(radii, np.zeros(n, dtype=np.intp), weight, 1, levels)
    mean = float(radii @ relative)
    interval, mean_interval = empty, empty.copy()
    if resamples:
        block = max(1, 100_000 // n)
        for start in range(0, resamples, block):
            part = draws[start : start + block]
            # Bootstrap IDs uniformly and retain their original time and mass weights.
            indices = rng.integers(0, n, (len(part), n))
            values, w = radii[indices], weight[indices]
            part[:, 0] = weighted_percentiles(values, w, percentile, method="inverted_cdf")
            part[:, 1] = np.sum(values * _normalized(w), axis=1)
        interval, mean_interval = np.percentile(draws, [16, 84], axis=0).T
    return _Statistics(
        "ok",
        effective,
        support,
        point[0],
        mean,
        np.array([lo[0], hi[0]]),
        interval,
        mean_interval,
        draws[:, 0],
        relative,
    )


def _selection(
    events: SplashbackEvents, i: int, sigma: float, weights: ArrayLike | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Events are resolved only on the continuous prefix of the branch.
    # Never smooth those events into a disjoint segment of the timeline.
    time = events.times_gyr[i]
    unique = np.empty(0, dtype=np.intp) if any(events.frame_reasons[: i + 1]) else events._unique()
    ages = np.asarray(events.apocentre_time.in_units("Gyr"))
    delta = ages[unique] - time
    take = np.abs(delta) <= 3 * sigma + _CLOCK_RTOL * (time + 3 * sigma)
    indices = unique[take]
    temporal = np.exp(-0.5 * (delta[take] / sigma) ** 2)
    if weights is None:
        factors = np.ones_like(temporal)
    else:
        factors = column_values(weights, "weights")
        if factors.shape != (len(events.ids),) or not np.all(np.isfinite(factors) & (factors >= 0)):
            raise ValueError("weights must be finite, nonnegative and aligned to query rows.")
        factors = factors[indices]
        valid = factors > 0
        indices, factors, temporal = indices[valid], factors[valid], temporal[valid]
    return indices, factors, temporal, ages[indices]


def _time_warnings(events: SplashbackEvents, i: int, sigma: float) -> list[str]:
    t = events.times_gyr
    warnings = list(events.warnings)
    # First orbits need the continuous prefix and two outputs after the turn.
    stop = next((j for j, reason in enumerate(events.frame_reasons) if reason is not None), len(t))
    lower, upper = t[i] - 3 * sigma, t[i] + 3 * sigma
    tolerance = _CLOCK_RTOL * upper
    if stop < 7 or t[3] > lower + tolerance or t[stop - 3] < upper - tolerance:
        warnings.append("time_window_clipped")
    if stop <= i:
        warnings.append("incomplete_history")
    if np.any(np.diff(t)[(t[:-1] <= upper) & (t[1:] >= lower)] > sigma + tolerance):
        warnings.append("coarse_sampling")
    return warnings


def _shape(
    axes: np.ndarray, sectors: list[_Statistics], warnings: list[str]
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Integrate the piecewise constant radial map only for a supported closed grid."""
    area = spherical_cell_areas(axes)
    interval = np.full(2, np.nan)
    if not len(axes):
        return area, np.nan, interval, np.nan
    if not np.isfinite(area).all():
        warnings.append("open_angular_grid")
    if any(s.status != "ok" for s in sectors):
        warnings.append("incomplete_directions")
    if "open_angular_grid" in warnings or "incomplete_directions" in warnings:
        return area, np.nan, interval, np.nan
    fraction = area / area.sum()
    radii = np.array([s.point for s in sectors])
    average = radii @ fraction
    scatter = np.sqrt(((radii / average - 1) ** 2) @ fraction)
    volume_radius = np.cbrt(radii**3 @ fraction)
    if len(sectors[0].draws):
        draws = np.column_stack([s.draws for s in sectors])
        interval = np.percentile(np.cbrt(draws**3 @ fraction), [16, 84])
    return area, float(volume_radius), interval, float(scatter)


def splashback_radius(
    events: SplashbackEvents,
    snapshot: int,
    *,
    dynamical_time_gyr: float | None = None,
    masses_msol: Mapping[int, float] | None = None,
    scale_factors: Mapping[int, float] | None = None,
    percentile: float = 75,
    smoothing: float = 0.2,
    min_effective: float = 10,
    min_time_weight: float | None = None,
    weights: ArrayLike | None = None,
    directions: ArrayLike | None = None,
    resamples: int = 0,
    seed: int = 0,
) -> SplashbackRadius:
    """Measure a time-local percentile and mean of resolved first-apocentre radii.

    Parameters
    ----------
    events : SplashbackEvents
        Particle histories measured in one consistently oriented halo frame.
    snapshot : int
        Output at which to estimate the event distribution.
    dynamical_time_gyr : float, optional
        Crossing time. Omit to use twice the reference radius divided by
        circular velocity from masses_msol.
    masses_msol : mapping, optional
        Total enclosed halo mass in solar masses by output. Use the same
        mass definition as the entry aperture throughout.
    scale_factors : mapping, optional
        Together with masses_msol, request growth over one crossing time.
    percentile : float, default 75
        Event percentile in [0, 100]. Different choices define different radii.
    smoothing : float, default 0.2
        Gaussian time width in crossing times. Truncated at three widths.
    min_effective : float, default 10
        Required effective count for the overall sample and for each cell.
    min_time_weight : float, optional
        Required Gaussian weight sum before particle weighting, default
        min_effective. Set zero to allow concentrations at the window edge.
    weights : array-like, optional
        Nonnegative relative particle weights in query order. Default equal.
    directions : array-like, optional
        Distinct unit vectors (cells, 3) for nearest-direction assignment.
    resamples : int, default 0
        Number of independent particle bootstrap replicates, zero or at least two.
    seed : int, default 0
        Nonnegative random seed.

    Returns
    -------
    SplashbackRadius
        Radii in kpc, sample support, optional directional estimates and
        logarithmic mass growth. Missing estimates are NaN.

    See Also
    --------
    splashback_events : Reconstruct the input from measured particle histories.

    Notes
    -----
    Multiply the time kernel by the supplied weights and invert the weighted
    empirical CDF. Only the first occurrence of each ID contributes.
    N_eff = (sum w)^2 / sum w^2. Bootstrap intervals omit stream correlations,
    centre and interpolation errors. The measurement is conditional on observed
    events, with no extrapolation or endpoint correction. The event_time_offset
    warning marks a weighted mean epoch more than one kernel width from
    the target. A break in the branch at or before the target excludes
    earlier events. Interpolate log mass and log scale factor in physical
    time to form Gamma = Delta ln M / Delta ln a over a continuous window.
    A spacing break before its first measured sample is allowed.
    For four or more directions surrounding the origin with all cells
    supported, integrate the piecewise constant radius cubed over solid
    angle. The angular grid and this summary do not locate a continuous caustic.

    References
    ----------
    Diemer (2017), arXiv:1703.09712, section 4.7.
    Mansfield et al. (2017), arXiv:1612.01531, equation 7.
    Shin & Diemer (2023), arXiv:2210.14262.

    Examples
    --------
    Use preloaded tracks with a known crossing time at output 30.

    >>> from pynbodyext.properties import splashback_events, splashback_radius
    >>> events = splashback_events(tracks, 200, times_gyr=ages)
    >>> value = splashback_radius(events, 30, dynamical_time_gyr=4, percentile=75)
    >>> assert value.count <= len(set(tracks.ids))
    """
    i = events.snapshots.index(as_integer(snapshot, "snapshot", 0))
    time = events.times_gyr[i]
    if not np.isfinite(time) or not np.isfinite(events.radius_kpc[i]):
        raise ValueError("Target snapshot needs a measured age and reference radius.")
    duration = _crossing_time(events, i, dynamical_time_gyr, masses_msol)
    sigma = _positive(smoothing, "1", "smoothing") * duration
    percentile = quantity_value(percentile, "1", "percentile")
    minimum = quantity_value(min_effective, "1", "min_effective")
    resamples = as_integer(resamples, "resamples", 0)
    if not 0 <= percentile <= 100 or minimum < 1 or resamples == 1:
        raise ValueError("Require percentile in [0, 100], min_effective >= 1 and zero or at least two resamples.")
    time_cut = minimum if min_time_weight is None else quantity_value(min_time_weight, "1", "min_time_weight")
    if time_cut < 0:
        raise ValueError("min_time_weight must be nonnegative.")
    seed = as_integer(seed, "seed", 0)
    rng = np.random.default_rng(seed)
    gamma, growth_status = _growth(events, i, duration, masses_msol, scale_factors)
    axes = np.empty((0, 3))
    if directions is not None:
        axes = direction_grid(column_values(directions, "directions", "1", vector=False), normalize=True)
    indices, factors, temporal, ages = _selection(events, i, sigma, weights)
    radii = np.asarray(events.apocentre_radius.in_units("kpc"))[indices]
    global_stats = _statistics(radii, factors, temporal, percentile, minimum, time_cut, resamples, rng)
    age = float(ages @ global_stats.weights) if len(ages) else np.nan
    warnings = _time_warnings(events, i, sigma)
    if np.isfinite(age) and abs(age - time) > sigma + _CLOCK_RTOL * (time + sigma):
        warnings.append("event_time_offset")
    groups = np.empty(0, dtype=int)
    cells: list[np.ndarray] = []
    if len(axes):
        vectors = events.direction[indices]
        valid = np.isfinite(vectors).all(axis=1)
        if not valid.all():
            warnings.append("missing_direction")
        cell = np.full(len(indices), -1, dtype=np.intp)
        cell[valid] = nearest_direction(vectors[valid], axes)
        groups, cells = group_rows(cell, len(axes))
    sectors = [
        _statistics(radii[k], factors[k], temporal[k], percentile, minimum, time_cut, resamples, rng) for k in cells
    ]
    area, volume, interval, scatter = _shape(axes, sectors, warnings)
    return SplashbackRadius(
        snapshot=snapshot,
        time_gyr=time,
        dynamical_time_gyr=duration,
        sigma_gyr=sigma,
        percentile=percentile,
        min_effective=minimum,
        min_time_weight=time_cut,
        resamples=resamples,
        seed=seed,
        status=global_stats.status,
        warnings=tuple(warnings),
        radius=SimArray(global_stats.point, "kpc"),
        mean=SimArray(global_stats.mean, "kpc"),
        ratio=float(global_stats.point / events.radius_kpc[i]),
        spread=SimArray(global_stats.spread, "kpc"),
        interval=SimArray(global_stats.interval, "kpc"),
        mean_interval=SimArray(global_stats.mean_interval, "kpc"),
        count=len(indices),
        effective_count=global_stats.effective,
        time_weight=global_stats.time_weight,
        weighted_time_gyr=age,
        query_indices=indices,
        weights=global_stats.weights,
        directions=axes,
        sector_status=tuple(s.status for s in sectors),
        sector_count=groups,
        sector_effective=np.array([s.effective for s in sectors]),
        sector_time_weight=np.array([s.time_weight for s in sectors]),
        solid_angles=SimArray(area, "sr"),
        volume_radius=SimArray(volume, "kpc"),
        volume_interval=SimArray(interval, "kpc"),
        angular_scatter=scatter,
        sector_radius=SimArray([s.point for s in sectors], "kpc"),
        sector_interval=SimArray(np.array([s.interval for s in sectors]).reshape(-1, 2), "kpc"),
        gamma=gamma,
        growth_status=growth_status,
    )
