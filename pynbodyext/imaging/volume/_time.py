"""Resolve physical sample times for camera poses and evolving volumes."""

from bisect import bisect_left
from collections.abc import Iterable, Iterator
from math import isfinite, ulp
from sys import maxsize
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units

_Tick = tuple[float, int, int, float]


def _gyr(value: Any) -> Any:
    """Promote SimArray times before conversion, while the unit is still available."""
    if np.ma.isMaskedArray(value):
        raise ValueError("Times cannot be masked.")
    if isinstance(value, (int, np.integer, np.ndarray)):
        raw = np.asarray(value)
        if raw.dtype.kind in "iu" and raw.itemsize >= 8:
            # An unrepresentable integer midpoint could otherwise round to an
            # exact snapshot and be emitted as a measurement. Compare Python
            # integers to avoid a mixed uint64/float comparison rounding both.
            large = raw > 2**53
            if raw.dtype.kind == "i":
                large |= raw < -(2**53)
            if np.any(large) and any(int(float(n)) != int(n) for n in raw[large]):
                raise ValueError("Integer times must be exactly representable. Rebase or rescale the timeline.")
    if isinstance(value, SimArray) and units.has_unit(value):
        if value.dtype.kind not in "iuf":
            raise ValueError("Supply real-valued times.")
        # A float32 conversion can move exact endpoints outside the schedule.
        return np.asarray(value.astype(float, copy=False).in_units("Gyr"))
    return value


def _vector(times: Iterable[Any]) -> Iterable[Any]:
    if isinstance(times, (str, bytes)) or (isinstance(times, np.ndarray) and times.ndim != 1):
        raise ValueError("Supply a one-dimensional time vector.")
    return _gyr(times)


def _frame_count(count: int | None, samples: Iterable[Any] | None, epochs: int, name: str) -> int | None:
    """Validate a uniform grid before planning camera or volume samples."""
    if count is None:
        return None
    if samples is not None:
        raise ValueError(f"Choose either times or {name}.")
    if isinstance(count, (bool, np.timedelta64)) or not isinstance(count, (int, np.integer)) or count < 2:
        raise ValueError(f"{name} must be an integer of at least two.")
    if int(count) > maxsize:
        raise ValueError(f"{name} exceeds the maximum Python sequence length.")
    if epochs < 2:
        raise ValueError("A uniform time grid requires at least two epochs.")
    return int(count)


def _bracket(times: tuple[float, ...], time: float, tolerance: float | None = None) -> _Tick:
    right = bisect_left(times, time)
    left = max(0, right - 1)
    nearest = min((left, min(right, len(times) - 1)), key=lambda i: abs(times[i] - time))
    if tolerance is None:
        # Explicit times can differ by a few ULPs after unit conversion.
        tolerance = 4 * max(ulp(times[nearest]), ulp(time))
    # At this scale even a midpoint or an extrapolated time could be mistaken
    # for an endpoint. Outside the interval, check the closest pair of epochs.
    upper = max(1, min(right, len(times) - 1))
    if len(times) > 1 and times[upper] - times[upper - 1] <= 4 * tolerance:
        tolerance = 0.0
    if abs(times[nearest] - time) <= tolerance:
        return times[nearest], nearest, nearest, 0.0
    if right == 0 or right == len(times):
        raise ValueError("Output times must lie within the input time interval.")
    fraction = (time - times[left]) / (times[right] - times[left])
    if not 0 < fraction < 1:
        raise ValueError("The requested blend fraction is unresolved.")
    return time, left, right, fraction


def _explicit(times: tuple[float, ...], samples: Iterable[Any]) -> Iterator[_Tick]:
    previous = -np.inf
    for sample in _vector(samples):
        t = scalar_in_units(_gyr(sample), "Gyr", "time")
        if not isfinite(t):
            raise ValueError("Output times must be finite.")
        tick = _bracket(times, t)
        if tick[0] <= previous:
            raise ValueError("Output times must be strictly increasing.")
        previous = tick[0]
        yield tick


def _schedule(times: tuple[float, ...], count: int | None) -> Iterator[_Tick]:
    """Yield time, source indices and right weight without a dense timeline."""
    if count is None:
        for i, time in enumerate(times):
            yield time, i, i, 0.0
        return
    start, stop = times[0], times[-1]
    intervals = count - 1
    spacing = (stop - start) / intervals
    if not 0 < spacing < np.inf:
        raise ValueError("The requested time grid is unresolved.")
    # Grid arithmetic is limited by the endpoint precision, including when
    # a relative-time sequence crosses zero. Never snap two ticks to one epoch.
    tolerance = min(4 * max(ulp(start), ulp(stop)), spacing / 4)
    previous = -np.inf
    for k in range(intervals + 1):
        time = stop if k == intervals else start + (stop - start) * (k / intervals)
        if k < intervals and time >= stop:
            raise ValueError("The requested time grid is unresolved. Reduce the frame count.")
        tick = _bracket(times, time, tolerance)
        if tick[0] <= previous:
            raise ValueError("The requested time grid is unresolved. Reduce the frame count.")
        previous = tick[0]
        yield tick
