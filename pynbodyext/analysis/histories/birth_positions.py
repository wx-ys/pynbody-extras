"""Birth-position measurements in the interpolated frames of a detached stellar timeline."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.stellar_features import formation_boundary
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.kernels.orbit_units import KPC_PER_MYR, physical, vectors
from pynbodyext.util.arrays import integer_ids, match_ids, scalar_in_units

_REASONS = (
    "valid",
    "missing_position",
    "outside_timeline",
    "gap",
    "missing_axis",
    "axis_tilt",
    "long_interval",
    "ambiguous_image",
)


def _derive_centre(
    first: Measurement, last: Measurement, u: np.ndarray, *, expanding: bool, hermite: bool, box: float | None
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Interpolate in one common chart, unwrapping the centre before differencing."""
    a0 = first["scale_factor"] if expanding else 1.0
    a1 = last["scale_factor"] if expanding else 1.0
    x0 = first["orientation"] @ np.asarray(first["center"]) / a0
    x1 = last["orientation"] @ np.asarray(last["center"]) / a1
    delta = minimum_image(x1 - x0, box)
    ambiguous = box is not None and bool((np.abs(delta) == 0.5 * box).any())
    line = x0 + u * delta
    if not hermite:
        return line, np.zeros(len(u)), ambiguous
    dt = (last["time_gyr"] - first["time_gyr"]) * 1000 * KPC_PER_MYR
    start = dt * (first["orientation"] @ np.asarray(first["bulk_velocity"])) / a0
    stop = dt * (last["orientation"] @ np.asarray(last["bulk_velocity"])) / a1
    shift = u * (1 - u) * ((1 - u) * (start - delta) + u * (delta - stop))
    return line + shift, np.linalg.norm(shift, axis=1), ambiguous


def _brackets(
    frames: Sequence[Measurement | None], dates: np.ndarray, sample: Measurement, expanding: bool
) -> tuple[np.ndarray, np.ndarray]:
    """An exact observation needs no neighbour. Never extrapolate to an earlier birth."""
    measured = np.array([i for i, f in enumerate(frames) if f is not None], dtype=int)
    key = "scale_factor" if expanding else "time_gyr"
    clock = np.array([formation_boundary(sample, f[key]) for f in frames if f is not None])
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Snapshot clock is unresolved at the precision of the stored births.")
    right = np.searchsorted(clock, dates)
    safe = np.minimum(right, len(clock) - 1)
    left = right - (clock[safe] != dates)
    ok = (left >= 0) & (right < len(clock))
    return np.where(ok, measured[np.clip(left, 0, len(clock) - 1)], -1), np.where(ok, measured[safe], -1)


def _fraction(first: Measurement, last: Measurement, clock: np.ndarray, temporal: bool) -> np.ndarray:
    key = "time_gyr" if temporal else "scale_factor"
    if first is last:
        if not np.allclose(clock, first[key], rtol=1e-6, atol=1e-10):
            raise ValueError("Supplied formation times disagree with the observed snapshot.")
        return np.zeros((len(clock), 1))
    fraction = (clock - first[key]) / (last[key] - first[key])
    if np.any((fraction < -1e-5) | (fraction > 1 + 1e-5)):
        raise ValueError("Supplied formation times disagree with the observed scale-factor brackets.")
    return np.clip(fraction, 0, 1)[:, None]


def _catalogue(
    sample: Measurement, ids: Any, position: Any, times_gyr: Any, expanding: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the independent catalogue in its own ID order before matching it to measured stars."""
    catalogue = integer_ids(ids, "birth IDs", unique=True)
    xyz = vectors(position, "kpc", "birth positions")
    if xyz.shape != (len(catalogue), 3):
        raise ValueError("Supply one three-vector per birth ID.")
    keys = sample["ids"]
    i, j = match_ids(keys, ids)
    dates = physical(sample["formation"], "1" if expanding else "Gyr", "formation")
    clock = dates.copy()
    if times_gyr is not None:
        times = physical(times_gyr, "Gyr", "times_gyr")
        if times.shape != (len(catalogue),) or (times <= 0).any():
            raise ValueError("Supply one positive formation time per birth ID.")
        clock[i] = times[j]
    return i, j, dates, clock, xyz


def birth_positions(
    frames: Sequence[Measurement | None],
    reasons: Sequence[str | None],
    sample: Measurement,
    ids: Any,
    position: Any,
    *,
    space: str,
    interpolation: str,
    times_gyr: Any,
    box_size: Any,
    max_interval: Any,
    max_tilt: float,
) -> Measurement:
    """Match recorded births to the two measured charts that bracket each formation coordinate."""
    expanding = sample["formation_kind"] == "scale_factor"
    if sample["formation"] is None or space != ("comoving" if expanding else "physical"):
        raise ValueError("Use physical birth positions for stored times and comoving positions for scale factors.")
    if interpolation not in ("linear", "hermite"):
        raise ValueError("Use linear or hermite centre interpolation.")
    hermite = interpolation == "hermite"
    if (not expanding and times_gyr is not None) or (expanding and hermite and times_gyr is None):
        raise ValueError("Supply times_gyr only for scale factors and always for their Hermite interpolation.")
    box = None if box_size is None else scalar_in_units(box_size, "kpc", "box_size")
    width = np.inf if max_interval is None else scalar_in_units(max_interval, "Gyr", "max_interval")
    if (box is not None and box <= 0) or width <= 0:
        raise ValueError("Use positive box size and maximum interval.")
    keys = sample["ids"]
    n = len(keys)
    i, j, dates, clock, xyz = _catalogue(sample, ids, position, times_gyr, expanding)
    lower, upper = _brackets(frames, dates, sample, expanding)
    duration = np.full(n, np.nan)
    radius = np.full(n, np.nan)
    shift = np.full(n, np.nan)
    reason = np.ones(n, dtype=np.int8)
    reason[i] = 2
    pairs = np.stack((lower[i], upper[i]), axis=1)
    for l, r in np.unique(pairs, axis=0):
        if l < 0:
            continue
        active = (lower[i] == l) & (upper[i] == r)
        rows = i[active]
        first, last = frames[l], frames[r]
        assert first is not None and last is not None
        dt = last["time_gyr"] - first["time_gyr"]
        duration[rows] = dt
        status = _chart_status(first, last, dt, width, r > l and (r != l + 1 or reasons[r] is not None), max_tilt)
        if status:
            reason[rows] = status
            continue
        u = _fraction(first, last, clock[rows], not expanding or times_gyr is not None)
        centre, change, ambiguous = _derive_centre(first, last, u, expanding=expanding, hermite=hermite, box=box)
        if ambiguous:
            reason[rows] = 7
            continue
        pole = (1 - u) * first["axis"] + u * last["axis"]
        pole /= np.linalg.norm(pole, axis=1)[:, None]
        relative = minimum_image(xyz[j[active]] - centre, box)
        use = np.ones(len(rows), bool) if box is None else ~(np.abs(relative) == box * 0.5).any(axis=1)
        scale = dates[rows] if expanding else np.ones(len(rows))
        reason[rows] = np.where(use, 0, 7)
        radius[rows[use]] = np.linalg.norm(np.cross(relative[use], pole[use]), axis=1) * scale[use]
        shift[rows[use]] = change[use] * scale[use]
    return Measurement(
        ids=keys.copy(),
        at=sample["snapshot"],
        radius=SimArray(radius, "kpc"),
        valid=reason == 0,
        reason=reason,
        reasons=_REASONS,
        lower_index=lower,
        upper_index=upper,
        duration=SimArray(duration, "Gyr"),
        center_correction=SimArray(shift, "kpc"),
        interpolation=interpolation,
        space=space,
        box_size=box,
        max_interval=None if max_interval is None else width,
        time_interpolation=not expanding or times_gyr is not None,
    )


def _chart_status(first: Measurement, last: Measurement, dt: float, width: float, gap: bool, max_tilt: float) -> int:
    if gap:
        return 3
    if dt > width:
        return 6
    x, y = first["axis"], last["axis"]
    if not np.isfinite(x + y).all():
        return 4
    tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(x, y)), x @ y))
    return 5 if tilt > max_tilt + 1e-12 else 0
