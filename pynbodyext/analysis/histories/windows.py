"""Physical time windows and sustained activity changes on detached branch tables."""

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from itertools import pairwise
from typing import Any, Literal, TypeAlias

import numpy as np
from pynbody import units as pu
from pynbody.array import SimArray

from pynbodyext.calculate.store.identity import sim_identity_key
from pynbodyext.calculate.study.definition import ObjectRef
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable, TimelineView
from pynbodyext.kernels.catalogue import column_unit, column_values, quantity_value
from pynbodyext.sublink import Key
from pynbodyext.util.arrays import array_unit_source, finite_number, linear_percentiles, physical_unit, scaled_values

from .events import EvolutionEvent, _series
from .evolution import SpinChange

__all__ = ["EventStack", "EventWindow", "event_windows", "quenching_events", "stack_events"]

_Galaxy: TypeAlias = tuple[str, str, str, str, Key]
_Preference: TypeAlias = Literal["nearest", "earlier", "later"]


@dataclass(frozen=True, slots=True, eq=False)
class EventWindow:
    """Measurements at requested offsets from one event.

    Attributes
    ----------
    event : EvolutionEvent or SpinChange
        Transition used for alignment.
    galaxy : tuple
        Persistent branch identity.
    anchor : tuple
        Reference snapshot and subhalo.
    time_gyr : float
        Cosmic time at the anchor in Gyr.
    offsets_gyr : tuple of float
        Requested times relative to the anchor in Gyr.
    keys : tuple
        Candidate snapshot and subhalo per offset, None if absent.
    actual_offsets_gyr : ndarray
        Candidate time minus reference time in Gyr.
    values : dict
        Sampled quantities indexed by field then offset.
    refs : dict
        Original receipts or None by field and offset.
    reasons : dict
        Failure status or None by field and offset.

    See Also
    --------
    event_windows : Select outputs on an event-relative clock.
    stack_events : Pool aligned data across events.

    Notes
    -----
    A nominal offset can correspond to a different observed time. Inspect actual_offsets_gyr to
    measure that mismatch.

    The galaxy identifier records the database, project, tree name, revision
    and branch root. The keys and actual offsets include candidate outputs
    rejected for tolerance or reuse. Missing samples have NaN values and a
    reason per field. Receipts identify original measurements where available.

    Examples
    --------
    Use history_table with masses M of 1, 3, 6, 3, 1, 3 Msol at the six
    outputs below. Assign a time of 0.1 Gyr per snapshot number.

    >>> from pynbodyext.properties import threshold_crossings, event_windows, stack_events
    >>> clock = {i: i / 10 for i in [4, 6, 7, 8, 10, 12]}
    >>> events = threshold_crossings(history_table, "M", 3, direction="falling")
    >>> windows = event_windows(history_table, events, ["M"], times_gyr=clock, offsets_gyr=[0])
    >>> (w,) = windows
    >>> assert w.keys[0] == w.anchor and w.actual_offsets_gyr[0] == 0
    """

    event: EvolutionEvent | SpinChange
    galaxy: _Galaxy
    anchor: Key
    time_gyr: float
    offsets_gyr: tuple[float, ...]
    keys: tuple[Key | None, ...]
    actual_offsets_gyr: np.ndarray
    values: dict[str, np.ndarray]
    refs: dict[str, tuple[SavedResultRef | None, ...]]
    reasons: dict[str, tuple[str | None, ...]]


@dataclass(frozen=True, slots=True, eq=False)
class EventStack:
    """Field percentiles in (percentile, offset) order and coverage per offset.

    Attributes
    ----------
    offsets_gyr : tuple of float
        Common time offsets relative to each event in Gyr.
    percentiles : tuple of float
        Requested levels in percent.
    weight_by : str
        Event or galaxy weighting selected for the sample.
    values : dict
        Field arrays indexed by level and offset in common field units.
    counts : dict
        Contributing output counts per field and offset.
    galaxy_counts : dict
        Distinct contributing branch counts per field and offset.

    See Also
    --------
    stack_events : Aggregate aligned event windows.

    Notes
    -----
    Galaxy weighting takes the within-branch median first. Comparing counts and galaxy_counts
    shows how much repeated sampling occurs within branches.

    Counts are distinct contributing observations. Galaxy counts are the
    numbers of distinct branches. Empty samples have NaN percentiles.

    Examples
    --------
    Use history_table with masses M of 1, 3, 6, 3, 1, 3 Msol at the six
    outputs below. Assign a time of 0.1 Gyr per snapshot number.

    >>> from pynbodyext.properties import threshold_crossings, event_windows, stack_events
    >>> clock = {i: i / 10 for i in [4, 6, 7, 8, 10, 12]}
    >>> events = threshold_crossings(history_table, "M", 3, direction="falling")
    >>> windows = event_windows(history_table, events, ["M"], times_gyr=clock, offsets_gyr=[0])
    >>> s = stack_events(windows, weight_by="galaxy")
    >>> assert s.galaxy_counts["M"][0] == s.counts["M"][0] == 1
    """

    offsets_gyr: tuple[float, ...]
    percentiles: tuple[float, ...]
    weight_by: str
    values: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]
    galaxy_counts: dict[str, np.ndarray]


def _time(value: float, name: str) -> Decimal:
    # Preserve ties and inclusive tolerances at decimal output times.
    return Decimal(str(finite_number(value, name)))


def _times(axis: TimelineView, mapping: Mapping[int, float]) -> list[Decimal]:
    times: list[Decimal] = []
    for snap in reversed(axis.snap_nums):
        if snap not in mapping:
            raise ValueError(f"Missing time for snapshot {snap}.")
        time = _time(mapping[snap], f"time for snapshot {snap}")
        if time < 0 or (times and time <= times[-1]):
            raise ValueError("Snapshot times must be nonnegative and strictly increasing.")
        times.append(time)
    return times


def _nearest(times: list[Decimal], target: Decimal, prefer: _Preference) -> int | None:
    if not times[0] <= target <= times[-1]:
        return None
    later = bisect_left(times, target)
    if times[later] == target or prefer == "later":
        return later
    earlier = later - 1
    if prefer == "earlier" or target - times[earlier] <= times[later] - target:
        return earlier
    return later


def _matches(
    times: list[Decimal], origin: Decimal, offsets: tuple[Decimal, ...], prefer: _Preference, tolerance: Decimal | None
) -> tuple[list[int | None], list[str | None]]:
    indices = []
    reasons: list[str | None] = [None] * len(offsets)
    closest: dict[int, tuple[Decimal, int]] = {}
    for i, offset in enumerate(offsets):
        target = origin + offset
        j = _nearest(times, target, prefer)
        indices.append(j)
        if j is None:
            reasons[i] = "outside_branch"
            continue
        error = abs(times[j] - target)
        if tolerance is not None and error > tolerance:
            reasons[i] = "outside_tolerance"
        elif j in closest and closest[j][0] <= error:
            reasons[i] = "repeated_snapshot"
        else:
            if j in closest:
                reasons[closest[j][1]] = "repeated_snapshot"
            closest[j] = (error, i)
    return indices, reasons


def _anchor(
    event: EvolutionEvent | SpinChange, inputs: Mapping[Key, ObjectRef], previous: Mapping[Key, Key]
) -> Key | None:
    if isinstance(event, SpinChange):
        if event.flipped and previous.get(event.later) != event.earlier:
            raise ValueError("Spin interval does not match the recorded branch.")
        return event.later if event.flipped else None
    if not isinstance(event, EvolutionEvent):
        raise ValueError("Expected EvolutionEvent or SpinChange records.")
    for key, ref in ((event.earlier, event.before_ref), (event.later, event.after_ref)):
        if ref is None:
            continue
        if key is None or key not in inputs:
            raise ValueError("Event receipt has no matching branch input.")
        obj = inputs[key]
        if ref.database_id != obj.database_id or sim_identity_key(ref.record_ref.sim_signature) != obj.key:
            raise ValueError("Event receipt does not match the branch input.")
    return event.anchor


def event_windows(
    table: StudyTable,
    events: Iterable[EvolutionEvent | SpinChange],
    fields: Iterable[str],
    *,
    times_gyr: Mapping[int, float],
    offsets_gyr: Iterable[float],
    tolerance_gyr: float | None = None,
    prefer: _Preference = "nearest",
    units: Mapping[str, str] | None = None,
) -> tuple[EventWindow, ...]:
    """Sample scalar fields at physical time offsets on the original branch.

    Parameters
    ----------
    table : StudyTable
        Original branch carrying the requested scalar columns.
    events : iterable of EvolutionEvent or SpinChange
        Events from that same branch. Only confirmed spin flips contribute.
    fields : iterable of str
        Scalar measurement labels.
    times_gyr : mapping
        Snapshot numbers to increasing cosmic times in Gyr.
    offsets_gyr : iterable of float
        Increasing time offsets from each anchor in Gyr.
    tolerance_gyr : float, optional
        Inclusive maximum mismatch in Gyr.
    prefer : {'nearest', 'earlier', 'later'}
        Direction for matching output times, default nearest.
    units : mapping, optional
        Desired unit string by column.

    Returns
    -------
    tuple of EventWindow
        One record per retained event containing aligned scalar arrays, actual offsets, keys,
        receipts and per-field reasons. Missing values are NaN.

    See Also
    --------
    stack_events : Combine aligned windows while accounting for shared outputs.

    Notes
    -----
    The target time is the anchor time plus the requested offset. Matching is discrete, so
    compare actual offsets before interpreting rapid evolution.

    Supply increasing cosmic times for all recorded snapshots, including
    gaps, and increasing offsets. For spin histories only confirmed flips
    are used, anchored at the later output. Supply events from this branch.
    Spin records carry only coordinates, so verify their origin separately.

    Select a snapshot at or before ("earlier"), at or after ("later"), or
    nearest to the target time. Nearest ties go to the earlier output.
    No extrapolation or interpolation is performed. The tolerance is
    inclusive. An output eligible for several offsets goes to the closest
    one, with ties going to the smaller offset. Selection precedes checking
    field availability, so a gap cannot be filled by a more distant neighbor.

    Examples
    --------
    Use history_table with masses 1, 3, 6, 3, 1 and 3 Msol at snapshots
    4, 6, 7, 8, 10 and 12. The toy clock advances by 0.1 Gyr per index.

    >>> from pynbodyext.properties import event_windows, threshold_crossings
    >>> events = threshold_crossings(history_table, "M", 3, direction="falling")
    >>> clock = {i: i / 10 for i in [4, 6, 7, 8, 10, 12]}
    >>> (window,) = event_windows(history_table, events, ["M"], times_gyr=clock, offsets_gyr=[0])
    >>> assert window.anchor[0] == 10 and float(window.values["M"][0]) == 1
    """
    axis = table.timeline
    if axis is None:
        raise ValueError("Expected a branch timeline.")
    if prefer not in ("nearest", "earlier", "later"):
        raise ValueError("prefer must be 'nearest', 'earlier' or 'later'.")
    labels = tuple(fields)
    if isinstance(fields, str) or not labels or len(set(labels)) != len(labels):
        raise ValueError("fields requires a sequence of distinct column labels.")
    targets = dict(units or {})
    if targets.keys() - set(labels):
        raise ValueError("Provide units only for selected fields.")
    offsets = tuple(_time(t, "offset") for t in offsets_gyr)
    if not offsets or any(a >= b for a, b in pairwise(offsets)):
        raise ValueError("offsets_gyr must be nonempty and strictly increasing.")
    tolerance = None if tolerance_gyr is None else _time(tolerance_gyr, "tolerance_gyr")
    if tolerance is not None and tolerance < 0:
        raise ValueError("tolerance_gyr must be nonnegative.")
    times = _times(axis, times_gyr)
    keys = [(snap, sid) for snap, sid, _ in reversed(axis.points)]
    origins = dict(zip(keys, times, strict=True))
    previous = {later: earlier for earlier, later in pairwise(keys)}
    # Validation uses the frozen inputs even when a later filter hides rows.
    measured = ((snap, sid) for snap, sid, gap in axis.points if gap is None)
    inputs = dict(zip(measured, table._definition.objects, strict=True))
    galaxy = (table._definition.database_id, axis.project, axis.name, axis.revision, keys[-1])
    series = {label: _series(table, label, targets.get(label), None) for label in labels}
    windows = []
    for event in events:
        anchor = _anchor(event, inputs, previous)
        if anchor is None:
            continue
        if anchor not in origins:
            raise ValueError("Event anchor is not on the recorded branch.")
        origin = origins[anchor]
        indices, rejected = _matches(times, origin, offsets, prefer, tolerance)
        values, refs, reasons = {}, {}, {}
        for label, (_, points, unit) in series.items():
            selected = [
                points[j] if j is not None and why is None else None for j, why in zip(indices, rejected, strict=True)
            ]
            data = np.asarray([np.nan if p is None or p.value is None else float(p.value) for p in selected])
            values[label] = SimArray(data, unit) if unit is not None else data
            refs[label] = tuple(p.ref if p else None for p in selected)
            reasons[label] = tuple(p.reason if p else why for p, why in zip(selected, rejected, strict=True))
        windows.append(
            EventWindow(
                event,
                galaxy,
                anchor,
                float(origin),
                tuple(map(float, offsets)),
                tuple(keys[j] if j is not None else None for j in indices),
                np.asarray([float(times[j] - origin) if j is not None else np.nan for j in indices]),
                values,
                refs,
                reasons,
            )
        )
    return tuple(windows)


def _common_values(windows: tuple[EventWindow, ...], field: str) -> tuple[np.ndarray, Any]:
    arrays = [window.values[field] for window in windows]
    sources = [column_unit(a) for a in arrays]
    target = next((unit for unit in sources if unit is not None), None)
    if target is not None:
        target = physical_unit(target)
    rows = []
    for array, source in zip(arrays, sources, strict=True):
        values = column_values(array, field)
        if source is None:
            if target is not None and np.isfinite(values).any():
                raise ValueError(f"Mixed unitless and unit-bearing values for {field}.")
            rows.append(values)
        else:
            owner = array_unit_source(array)
            context = owner.conversion_context() if hasattr(owner, "conversion_context") else {}
            try:
                rows.append(scaled_values(values, source.ratio(target, **context)))
            except (pu.UnitsException, KeyError) as exc:
                raise ValueError(f"Incompatible units for {field}.") from exc
    return np.asarray(rows), target


def _observations(
    windows: tuple[EventWindow, ...],
    field: str,
    index: int,
    column: np.ndarray,
    versions: Mapping[tuple[str, str], str],
) -> dict[_Galaxy, dict[Key, float]]:
    """Compare each sampled cell before dropping missing values or pooling branches."""
    samples: dict[tuple[_Galaxy, Key], dict[SavedResultRef | None, tuple[float, str | None, Any]]] = {}
    for window, value in zip(windows, column, strict=True):
        key = window.keys[index]
        reason = window.reasons[field][index]
        if key is None or reason in ("outside_branch", "outside_tolerance", "repeated_snapshot"):
            continue
        ref = window.refs[field][index]
        copies = samples.setdefault((window.galaxy, key), {})
        source = column_unit(window.values[field])
        if ref in copies:
            previous, why, unit = copies[ref]
            same = previous == value or (np.isnan(previous) and np.isnan(value))
            if not same and source != unit:
                same = np.isclose(previous, value, rtol=4 * np.finfo(float).eps, atol=0)
            if reason != why or not same:
                raise ValueError(f"Conflicting values or validity for {field} at {key}.")
            continue
        copies[ref] = (value, reason, source)

    result: dict[_Galaxy, dict[Key, float]] = {}
    for (galaxy, key), copies in samples.items():
        addresses = {(r.database_id, r.cache_key) if r is not None else None for r in copies}
        if len(addresses) != 1:
            raise ValueError(f"Conflicting input or calculation receipts for {field} at {key}.")
        address = next(iter(addresses))
        choices = list(copies.values())
        if address is not None and address in versions:
            requested = versions[address]
            choices = [sample for r, sample in copies.items() if r is not None and r.version_id == requested]
        if len(choices) != 1:
            raise ValueError(f"Conflicting or missing version for {field} at {key}. Select one available version.")
        value, reason, _ = choices[0]
        if reason is None and np.isfinite(value):
            result.setdefault(galaxy, {})[key] = value
    return result


def stack_events(
    windows: Iterable[EventWindow],
    *,
    percentiles: Iterable[float] = (16, 50, 84),
    weight_by: Literal["event", "galaxy"] = "event",
    versions: Mapping[tuple[str, str], str] | None = None,
) -> EventStack:
    """Combine aligned windows from one or more detached histories.

    Parameters
    ----------
    windows : iterable of EventWindow
        Events sampled on identical time offsets.
    percentiles : iterable of float, optional
        Requested percent levels.
    weight_by : {'event', 'galaxy'}, optional
        Unit contributing to the distribution.
    versions : mapping, optional
        Choose a pinned version ID by (receipt.database_id, receipt.cache_key).
        A requested version must be present wherever that address contributes.

    Returns
    -------
    EventStack
        Percentiles and coverage for each field at each offset.

    See Also
    --------
    event_windows : Extract observations at event-relative offsets.

    Notes
    -----
    Event weighting can give branches with frequent changes greater influence.

    Concatenate the event windows of several branches to compare galaxies.
    Each field is converted to the first available physical unit. Select matching
    scientific definitions for all branches. At each offset a given output
    on one branch contributes once, even across overlapping events. The
    "galaxy" option takes a median within each branch before evaluating
    the requested percentiles across branches. Duplicates require consistent
    receipts, values and validity. Different versions of one calculation
    require explicit selection. Time-rejected candidates do not contribute.

    Examples
    --------
    Use history_table with masses M of 1, 3, 6, 3, 1, 3 Msol at the six
    outputs below.

    >>> from pynbodyext.properties import threshold_crossings, event_windows, stack_events
    >>> clock = {i: i / 10 for i in [4, 6, 7, 8, 10, 12]}
    >>> events = threshold_crossings(history_table, "M", 3, direction="falling")
    >>> windows = event_windows(history_table, events, ["M"], times_gyr=clock, offsets_gyr=[0])
    >>> assert float(stack_events(windows, percentiles=[50]).values["M"][0, 0]) == 1
    """
    group = tuple(windows)
    if not group:
        raise ValueError("Provide at least one event window.")
    if weight_by not in ("event", "galaxy"):
        raise ValueError("weight_by must be 'event' or 'galaxy'.")
    levels = tuple(finite_number(p, "percentile") for p in percentiles)
    if not levels or not all(0 <= p <= 100 for p in levels):
        raise ValueError("Expected percentiles in [0, 100].")
    offsets, labels = group[0].offsets_gyr, group[0].values.keys()
    if any(w.offsets_gyr != offsets for w in group):
        raise ValueError("Event offsets must match.")
    if any(w.values.keys() != labels for w in group):
        raise ValueError("Event fields must match.")
    values, counts, galaxy_counts = {}, {}, {}
    for label in labels:
        raw, unit = _common_values(group, label)
        output = np.full((len(levels), len(offsets)), np.nan)
        counts[label] = np.zeros(len(offsets), dtype=int)
        galaxy_counts[label] = np.zeros(len(offsets), dtype=int)
        for i, column in enumerate(raw.T):
            by_galaxy = _observations(group, label, i, column, versions or {})
            if by_galaxy:
                samples = [list(row.values()) for row in by_galaxy.values()]
                counts[label][i] = sum(map(len, samples))
                galaxy_counts[label][i] = len(samples)
                data = (
                    [linear_percentiles(s, (50.0,))[0] for s in samples]
                    if weight_by == "galaxy"
                    else np.concatenate(samples)
                )
                output[:, i] = linear_percentiles(data, levels)
        values[label] = SimArray(output, unit) if unit is not None else output
    return EventStack(offsets, levels, weight_by, values, counts, galaxy_counts)


def quenching_events(
    table: StudyTable,
    label: str,
    threshold: float | str | SimArray,
    *,
    times_gyr: Mapping[int, float],
    min_duration_gyr: float,
    max_gap_gyr: float | None = None,
) -> tuple[EvolutionEvent, ...]:
    """Identify sustained quenching and rejuvenation from specific SFR.

    Parameters
    ----------
    table : StudyTable
        Time-ordered branch measurements.
    label : str
        Specific star formation rate field.
    threshold : scalar or str
        Cut delimiting active systems.
    times_gyr : mapping
        Snapshot numbers mapped to cosmic time.
    min_duration_gyr : float
        Minimum observed span in the changed state.
    max_gap_gyr : float or None, optional
        Largest allowed separation of observations.

    Returns
    -------
    tuple of EvolutionEvent
        Confirmed state changes in branch order.

    See Also
    --------
    event_windows : Compare observables around each transition.

    Notes
    -----
    The test uses sSFR < threshold. Irregular cadence limits the detectable duration.

    The threshold must be positive. Numbers use inverse years. Values at
    or above the threshold count as active. The first valid sample defines
    the initial state. Accept a change only once successive observations
    in the new state span at least min_duration_gyr. Anchor it at the first
    changed output and retain both measurements bracketing the crossing.
    Brief excursions leave the confirmed state unchanged. Missing values
    or gaps longer than max_gap_gyr restart the history.

    Examples
    --------
    Use a table activity with a sustained drop below 1/Gyr at output
    5 and recovery at 8, and its cosmic times clock.

    >>> from pynbodyext.properties import quenching_events
    >>> low, high = quenching_events(activity, "sSFR", "1 Gyr^-1", times_gyr=clock, min_duration_gyr=0.2)
    >>> assert low.anchor[0] == 5 and high.anchor[0] == 8
    """
    duration = _time(min_duration_gyr, "min_duration_gyr")
    limit = None if max_gap_gyr is None else _time(max_gap_gyr, "max_gap_gyr")
    if duration < 0 or (limit is not None and limit <= 0):
        raise ValueError("min_duration_gyr must be nonnegative and max_gap_gyr positive.")
    axis, points, unit = _series(table, label, "yr^-1", None)
    cut = quantity_value(threshold, unit, "threshold")
    if cut <= 0:
        raise ValueError("The specific SFR threshold must be positive.")
    times = _times(axis, times_gyr)
    confirmed = None
    start = None
    events = []
    for i, point in enumerate(points):
        if point.value is None or (limit is not None and i and times[i] - times[i - 1] > limit):
            confirmed = start = None
        if point.value is None:
            continue
        if float(point.value) < 0:
            raise ValueError("Specific SFR must be nonnegative.")
        active = point.reaches(cut, threshold)
        if confirmed is None or active == confirmed:
            confirmed, start = active, None
            continue
        if start is None:
            start = i
        if times[i] - times[start] >= duration:
            a, b = points[start - 1], points[start]
            assert b.key is not None
            events.append(
                EvolutionEvent(
                    "rejuvenation" if active else "quenching", b.key, a.key, b.key, a.value, b.value, a.ref, b.ref, None
                )
            )
            confirmed, start = active, None
    return tuple(events)
