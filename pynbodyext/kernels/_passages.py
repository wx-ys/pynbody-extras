"""Measure ordered, time-bracketed turns of continuously observed particle radii."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .intervals import first_index

# Compact classification by frame and query. Missing is distinct from inconclusive.
PHASES = ("unknown", "missing", "first_infall", "orbiting")
# Normalization and a three-component dot product each round, even at 60 degrees.
_COS_ATOL = 8 * np.finfo(float).eps


@dataclass
class _Turn:
    """Indices include a possible pair of tied extrema and their outside neighbours."""

    first: np.ndarray
    last: np.ndarray
    resolved: np.ndarray
    time: np.ndarray
    radius: np.ndarray
    sampled: np.ndarray


def _turn(
    times: np.ndarray, radius: np.ndarray, step: np.ndarray, start: np.ndarray, stop: np.ndarray, sense: int
) -> _Turn:
    """Resolve only the first reversal. Two changes on each side must agree."""
    n, size = radius.shape
    rows = np.arange(size)
    # step[i] is the direction leaving sample i. Include the entrance sample.
    eligible = (np.arange(n)[:, None] >= start) & (np.arange(n)[:, None] + 1 < stop)
    first = first_index(eligible & (step * sense >= 0))
    k = np.minimum(first, n - 1)
    last = first + (step[k, rows] == 0)
    supported = (first >= 2) & (last + 2 < stop)
    j = rows[supported]
    left, right = first[j], last[j]
    supported[j] &= (
        (step[left - 2, j] == -sense)
        & (step[left - 1, j] == -sense)
        & (step[right, j] == sense)
        & (step[right + 1, j] == sense)
    )
    t = np.full(size, np.nan)
    r = np.full(size, np.nan)
    sampled = supported & (first != last)
    j = rows[sampled]
    t[j] = 0.5 * (times[first[j]] + times[last[j]])
    r[j] = radius[first[j], j]

    # The vertex of the unique local quadratic on unequal time intervals.
    j = rows[supported & ~sampled]
    k = first[j]
    before, after = times[k] - times[k - 1], times[k + 1] - times[k]
    mid = radius[k, j]
    backward = (mid - radius[k - 1, j]) / before
    forward = (radius[k + 1, j] - mid) / after
    a = (forward - backward) / (before + after)
    b = backward + a * before
    offset = -0.5 * b / a
    height = mid + 0.5 * b * offset
    # A cusp at the origin can produce an unphysical negative vertex.
    excursion = np.maximum(abs(radius[k - 1, j] - mid), abs(radius[k + 1, j] - mid))
    fallback = (height < 0) | (offset < -before) | (offset > after) | (abs(height - mid) > excursion)
    sampled[j] = fallback
    t[j] = times[k] + np.where(fallback, 0, offset)
    r[j] = np.where(fallback, mid, height)
    return _Turn(first, last, supported, t, r, sampled)


def _velocity_turn(
    turn: _Turn, times: np.ndarray, radii: np.ndarray, derivative: np.ndarray, sense: int, reversal: np.ndarray
) -> np.ndarray:
    """Bracket a reversal in d(r²)/dt and refine it using a cubic Hermite segment."""
    j = np.flatnonzero(turn.resolved)
    middle = turn.first[j]
    # A positive derivative at a sampled minimum places the true minimum
    # in the previous interval. Reverse this rule at a maximum.
    left = middle - (sense * derivative[middle, j] > 0)
    right = left + 1
    d0 = derivative[left, j]
    d1 = derivative[right, j]
    supported = (
        (sense * derivative[left - 1, j] < 0)
        & (sense * d0 <= 0)
        & (sense * d1 >= 0)
        & (sense * derivative[right + 1, j] > 0)
        & (d0 != d1)
    )
    # Do not promote a later reversal to the first. Equal sampled
    # extrema must straddle the turn to describe a single reversal.
    supported &= reversal[j] >= middle
    supported &= (middle == turn.last[j]) | ((left == middle) & (d0 != 0) & (d1 != 0))
    dt = times[right] - times[left]
    y0 = radii[left, j] ** 2
    change = radii[right, j] ** 2 - y0
    c = dt * d0
    b = 3 * change - 2 * c - dt * d1
    a = c + dt * d1 - 2 * change
    # At a stationary sample, the other root of the derivative can lie
    # inside either adjacent interval. Check the curvature on both sides
    # before accepting the endpoint as a minimum or maximum.
    previous = left - 1
    incoming = 3 * (radii[previous, j] ** 2 - y0) + (times[left] - times[previous]) * derivative[previous, j]
    supported &= (d0 != 0) | ((sense * incoming >= 0) & (sense * b >= 0))
    supported &= (d1 != 0) | (sense * (3 * a + b) >= 0)
    # The derivative is quadratic with one bracketed zero. Bisection
    # avoids cancellation for a nearly linear derivative or endpoint root.
    lo, hi = np.zeros(len(j)), np.ones(len(j))
    for _ in range(42):
        u = 0.5 * (lo + hi)
        before = sense * ((3 * a * u + 2 * b) * u + c) < 0
        lo, hi = np.where(before, u, lo), np.where(before, hi, u)
    u = np.where(d0 == 0, 0, np.where(d1 == 0, 1, 0.5 * (lo + hi)))
    y = y0 + u * (c + u * (b + u * a))
    tolerance = 64 * np.finfo(float).eps * (y0 + np.abs(change))
    supported &= np.isfinite(y) & (y >= -tolerance) & (sense * (y - radii[middle, j] ** 2) <= tolerance)
    turn.time[j] = times[left] + dt * u
    turn.radius[j] = np.sqrt(np.maximum(0, y))
    turn.sampled[j] = False
    turn.resolved[j] = supported
    return j[~supported]


def _resolve(
    turn: _Turn,
    name: str,
    rows: np.ndarray,
    start: np.ndarray,
    gap: np.ndarray,
    stop: np.ndarray,
    times: np.ndarray,
    radii: np.ndarray,
    derivative: np.ndarray | None,
    out: dict[str, np.ndarray],
) -> np.ndarray:
    """Record obstructions and return the first evidence ending the approach."""
    why = out["reasons"]
    why[rows] = _turn_reason(turn, name, gap, stop, len(times))[rows]
    if derivative is None:
        return turn.first
    sense = 1 if name == "pericentre" else -1
    flipped = derivative > 0 if sense == 1 else derivative < 0
    reversal = first_index(flipped & (np.arange(len(times))[:, None] >= start))
    conflict = _velocity_turn(turn, times, radii, derivative, sense, reversal)
    why[conflict] = name + "_velocity_conflict"
    return np.minimum(turn.first, reversal)


def _turn_reason(turn: _Turn, name: str, gap: np.ndarray, stop: np.ndarray, n: int) -> np.ndarray:
    reason = np.where(turn.first == n, "no_" + name, "unresolved_" + name).astype(object)
    interrupted = (stop < n) & (turn.last + 2 >= stop)
    reason[interrupted] = gap[interrupted]
    return reason


def _directions(xyz: np.ndarray) -> np.ndarray:
    length = np.hypot.reduce(xyz, axis=1, keepdims=True)
    return np.divide(xyz, length, out=np.full_like(xyz, np.nan), where=length > 0)


def _apocentre_frame(
    times: np.ndarray, xyz: np.ndarray, coverage: np.ndarray, turn: _Turn, j: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Use the same enclosing outputs for the direction and the usable radius."""
    k = turn.first[j]
    k = k - (turn.time[j] < times[k])
    f = (turn.time[j] - times[k]) / (times[k + 1] - times[k])
    limit = coverage[k]
    bounded = np.isfinite(limit)
    limit[bounded] += f[bounded] * (coverage[k[bounded] + 1] - limit[bounded])
    offset = xyz[k, j] * (1 - f[:, None]) + xyz[k + 1, j] * f[:, None]
    return _directions(offset), limit


def _record_turn(
    out: dict[str, np.ndarray], name: str, turn: _Turn, snaps: np.ndarray, rows: np.ndarray, radii: np.ndarray
) -> None:
    out[name + "_time"][rows] = turn.time[rows]
    out[name + "_radius"][rows] = turn.radius[rows]
    out[name + "_sampled"][rows] = turn.sampled[rows]
    left = radii[turn.first[rows] - 1, rows]
    right = radii[turn.last[rows] + 1, rows]
    out[name + "_span"][rows] = np.maximum(abs(left - turn.radius[rows]), abs(right - turn.radius[rows]))
    out[name + "_bracket"][rows, 0] = snaps[turn.first[rows] - 1]
    out[name + "_bracket"][rows, 1] = snaps[turn.last[rows] + 1]


def _minimum_cosine(
    xyz: np.ndarray, j: np.ndarray, before: np.ndarray, first: np.ndarray, last: np.ndarray
) -> np.ndarray:
    """A fast eccentric passage can turn back toward the initial direction."""
    incoming = _directions(xyz[before, j])
    cosine = np.full(len(j), np.nan)
    for k in (first - 1, first, last, last + 1, last + 2):
        cosine = np.fmin(cosine, np.sum(incoming * _directions(xyz[k, j]), axis=1))
    return np.clip(cosine, -1, 1)


def _prior_reversal(xyz: np.ndarray, step: np.ndarray, limit: np.ndarray, max_cos: float | None) -> np.ndarray:
    """Flag a possible wide pericentre before entry without assigning an orbit."""
    n, size = step.shape
    prior = np.full(size, n)
    if n < 5 or not np.any(limit >= 5):
        return prior
    pairs = step[:-1] + step[1:]
    for tie in (0, 1):
        # Two steps inward, an optional tie, then two steps outward.
        count = n - 4 - tie
        candidate = (pairs[:count] == -2) & (pairs[2 + tie : n - 2] == 2)
        if tie:
            candidate &= step[2 : 2 + count] == 0
        before, j = np.nonzero(candidate & (np.arange(4 + tie, n)[:, None] < limit))
        if not len(j):
            continue
        first = before + 2
        if max_cos is not None:
            cosine = _minimum_cosine(xyz, j, before, first, first + tie)
            keep = cosine <= max_cos + _COS_ATOL
            j, first = j[keep], first[keep]
        np.minimum.at(prior, j, first)
    return prior


def _pericentres(
    xyz: np.ndarray,
    turn: _Turn,
    entry: np.ndarray,
    aperture: np.ndarray,
    min_excursion: float,
    max_cos: float | None,
    out: dict[str, np.ndarray],
) -> np.ndarray:
    """Require a radial excursion and optionally reject a same-side jitter."""
    j = np.flatnonzero(turn.resolved)
    cosine = _minimum_cosine(xyz, j, entry[j] - 1, turn.first[j], turn.last[j])
    out["pericentre_cos"][j] = cosine
    shallow = turn.radius[j] > aperture[entry[j]] * (1 - min_excursion)
    out["reasons"][j[shallow]] = "shallow_pericentre"
    if max_cos is not None:
        veto = ~np.isfinite(cosine) | (cosine > max_cos + _COS_ATOL)
        out["reasons"][j[veto]] = "angular_veto"
        shallow |= veto
    return j[~shallow]


def _classify(
    phase: np.ndarray,
    times: np.ndarray,
    present: np.ndarray,
    covered: np.ndarray,
    step: np.ndarray,
    derivative: np.ndarray | None,
    infall_stop: np.ndarray,
    peri: _Turn,
    confirmed: np.ndarray,
) -> None:
    """Retrospective phase labels use evidence available on each side of pericentre."""
    phase[~present] = 1
    # An observed initial approach is evidence of infall only while continuous.
    frames = np.arange(1, len(times))[:, None]
    approaching = (step[:-1] < 0) & (frames < infall_stop)
    if derivative is not None:
        approaching &= derivative[1:] < 0
    phase[1:][approaching] = 2
    phase[:, confirmed] = np.where(
        covered[:, confirmed] & (times[:, None] >= peri.time[confirmed]), 3, phase[:, confirmed]
    )
    # A measured minimum slightly after its central snapshot leaves that
    # snapshot on the inbound leg.
    j = confirmed[times[peri.first[confirmed]] < peri.time[confirmed]]
    phase[peri.first[j], j] = 2


def _continuous_prefix(present: np.ndarray, covered: np.ndarray, breaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Locate the first unusable sample and preserve branch-level reasons."""
    n, size = present.shape
    rows = np.arange(size)
    broken = np.array([reason is not None for reason in breaks])
    stop = first_index(~covered | broken[:, None])
    end = np.minimum(stop, n - 1)
    gap = np.where(present[end, rows], "outside_coverage", "particle_missing").astype(object)
    has_reason = broken[end]
    gap[has_reason] = breaks[end[has_reason]]
    return stop, gap


def passages(
    xyz: np.ndarray,
    velocity: np.ndarray | None,
    present: np.ndarray,
    times: np.ndarray,
    snaps: np.ndarray,
    breaks: np.ndarray,
    aperture: np.ndarray,
    coverage: np.ndarray,
    min_excursion: float,
    max_cos: float | None,
    out: dict[str, np.ndarray],
) -> None:
    """Fill one bounded block of event columns. Never restart after a coverage break."""
    n, size = present.shape
    rows = np.arange(size)
    r = np.hypot.reduce(xyz, axis=-1)
    if not np.all(np.isfinite(r[present])):
        raise ValueError("Observed physical separations must be finite.")
    covered = present & (r <= coverage[:, None])
    stop, gap = _continuous_prefix(present, covered, breaks)
    entry = first_index((r < aperture[:, None]) & covered)
    # The final padded step cannot participate in a turn.
    step = np.zeros((n, size), dtype=np.int8)
    dr = np.diff(r, axis=0)
    tolerance = 16 * np.finfo(float).eps * np.maximum(r[1:], r[:-1])
    step[:-1] = (dr > tolerance).astype(np.int8) - (dr < -tolerance).astype(np.int8)
    prior = _prior_reversal(xyz, step, np.minimum(entry, stop), max_cos)
    gap[prior < stop] = "prior_reversal"
    stop = np.minimum(stop, prior)
    why = out["reasons"]
    why[:] = np.where(stop < n, gap, "no_entry")
    hit = entry < stop
    why[hit & (entry == 0)] = "left_censored"
    swept = hit & (entry > 0) & (step[entry - 1, rows] != -1)
    why[swept] = "boundary_sweep"
    entered = hit & (entry > 0) & ~swept
    j = rows[entered]
    out["entry_bracket"][j, 0] = snaps[entry[j] - 1]
    out["entry_bracket"][j, 1] = snaps[entry[j]]
    start = np.where(entered, entry, n)
    peri = _turn(times, r, step, start, stop, 1)
    derivative = None if velocity is None else 2 * np.einsum("ijk,ijk->ij", xyz, velocity)
    reversal = _resolve(peri, "pericentre", j, start, gap, stop, times, r, derivative, out)
    confirmed = _pericentres(xyz, peri, entry, aperture, min_excursion, max_cos, out)
    _record_turn(out, "pericentre", peri, snaps, confirmed, r)
    infall_stop = np.minimum(stop, np.where(entered, reversal, entry))
    _classify(out["phase"], times, present, covered, step, derivative, infall_stop, peri, confirmed)

    start = np.full(size, n)
    start[confirmed] = peri.last[confirmed] + 1
    apo = _turn(times, r, step, start, stop, -1)
    _resolve(apo, "apocentre", confirmed, start, gap, stop, times, r, derivative, out)
    j = rows[apo.resolved]
    shallow = apo.radius[j] - peri.radius[j] < min_excursion * aperture[entry[j]]
    why[j[shallow]] = "shallow_apocentre"
    j = j[~shallow]
    direction, limit = _apocentre_frame(times, xyz, coverage, apo, j)
    outside = apo.radius[j] > limit
    why[j[outside]] = "outside_coverage"
    j = j[~outside]
    _record_turn(out, "apocentre", apo, snaps, j, r)
    out["direction"][j] = direction[~outside]
    why[j] = None
