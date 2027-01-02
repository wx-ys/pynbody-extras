"""Scalar changes on a detached main branch, in chronological order."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, TypeAlias

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable, TimelineView
from pynbodyext.kernels.catalogue import column_unit, quantity_value
from pynbodyext.sublink import Key, SubLinkTree
from pynbodyext.util._integers import as_integer

__all__ = ["EvolutionEvent", "merger_changes", "threshold_crossings"]

Scalar: TypeAlias = SimArray | float


@dataclass(frozen=True, slots=True)
class EvolutionEvent:
    """A recorded transition with its endpoints and original result receipts.

    Attributes
    ----------
    kind : str
        Transition type, such as falling or merger.
    anchor : tuple
        Snapshot and subhalo identifying the event.
    earlier : tuple or None
        Earlier comparison key when available.
    later : tuple or None
        Later comparison key when available.
    before : scalar or None
        Earlier measured value in the selected units.
    after : scalar or None
        Later measured value in the same units.
    before_ref : SavedResultRef or None
        Earlier measurement receipt.
    after_ref : SavedResultRef or None
        Later measurement receipt.
    reason : str or None
        Cause of an unavailable comparison.
    progenitors : tuple
        Direct merger progenitor keys, main progenitor first.
    mass_ratios : tuple
        Smaller-to-larger mass ratios against the main progenitor, None for unavailable pairs.

    See Also
    --------
    threshold_crossings : Detect changes across a scalar cut.
    merger_changes : Compare measurements around mergers.

    Notes
    -----
    The delta property subtracts before from after. Fractional change divides this difference by
    before and is unavailable at a zero baseline.

    The anchor is the first descendant for mergers and the second point
    for threshold crossings. A reason indicates an incomplete comparison.
    Each mass ratio corresponds to one progenitor after the first one.

    Examples
    --------
    Use history_table where mass M first falls below 3 Msol by changing
    from 3 to 1 Msol between outputs 8 and 10.

    >>> from pynbodyext.properties import threshold_crossings
    >>> e = threshold_crossings(history_table, "M", 3, direction="falling")[0]
    >>> assert e.anchor[0] == 10 and float(e.delta) == -2
    """

    kind: str
    anchor: Key
    earlier: Key | None
    later: Key | None
    before: Scalar | None
    after: Scalar | None
    before_ref: SavedResultRef | None
    after_ref: SavedResultRef | None
    reason: str | None
    progenitors: tuple[Key, ...] = ()
    mass_ratios: tuple[float | None, ...] = ()

    @property
    def delta(self) -> Scalar | None:
        """Later minus earlier, in the column's selected units.

        Notes
        -----
        Both measurements must be present and the event reason must be None.
        An incomplete comparison returns None, even if one endpoint is zero.

        Examples
        --------
        Given a complete event with values 8 and 2 in the same units.

        >>> assert float(event.delta) == -6
        """
        if self.reason is not None or self.before is None or self.after is None:
            return None
        return self.after - self.before

    @property
    def fractional_change(self) -> float | None:
        """Signed difference divided by the earlier value, undefined at zero.

        Notes
        -----
        Return (after - before) / before as a dimensionless float. A zero
        baseline, missing endpoint or incomplete comparison gives None.
        A decline from a positive baseline has a negative sign.

        Examples
        --------
        Given complete events with 8 to 2 and 0 to 2 in one column.

        >>> assert event.fractional_change == -0.75
        >>> assert from_zero.fractional_change is None
        """
        change = self.delta
        if change is None or self.before is None or float(self.before) == 0:
            return None
        return float(change) / float(self.before)


@dataclass(frozen=True, slots=True)
class _Point:
    key: Key | None
    value: Scalar | None
    ref: SavedResultRef | None
    reason: str | None
    converted: bool = False

    def reaches(self, cut: float, threshold: Any) -> bool:
        """Account for ratio and product rounding only on converted comparisons."""
        assert self.value is not None
        value = float(self.value)
        if value >= cut:
            return True
        converted_cut = isinstance(threshold, str) or (
            column_unit(threshold) is not None and column_unit(threshold) != column_unit(self.value)
        )
        return bool((self.converted or converted_cut) and abs(value - cut) <= 2 * np.finfo(float).eps * abs(cut))


_OUTSIDE = _Point(None, None, None, "outside_branch")


def _series(
    table: StudyTable, label: str, units: str | None, max_snapshot_gap: int | None
) -> tuple[TimelineView, list[_Point], Any]:
    axis = table.timeline
    if axis is None:
        raise ValueError("A StudyTable with a branch timeline is required.")
    if max_snapshot_gap is not None:
        as_integer(max_snapshot_gap, "max_snapshot_gap")
    column = axis.column(label, units=units)
    if column.dtype.kind not in "iuf":
        raise ValueError("Expected a real scalar column.")
    unit = getattr(column, "units", None)
    cells = axis.cells_for_label(label)
    points = []
    for index, (snap, subhalo, _) in enumerate(axis.points):
        key = (snap, subhalo)
        cell = cells[key]
        if not cell.has_value:
            points.append(_Point(key, None, cell.ref, cell.reason or cell.status))
        elif not np.isfinite(column[index]):
            points.append(_Point(key, None, cell.ref, "nonfinite"))
        else:
            number = float(column[index])
            value = SimArray(number, unit) if unit is not None else number
            converted = units is not None and unit is not None and column_unit(cell.value) != unit
            points.append(_Point(key, value, cell.ref, None, converted))
    points.reverse()
    return axis, points, unit


def _gap(first: _Point, second: _Point, limit: int | None) -> bool:
    return (
        limit is not None and first.key is not None and second.key is not None and second.key[0] - first.key[0] > limit
    )


def threshold_crossings(
    table: StudyTable,
    label: str,
    threshold: float | str | SimArray,
    *,
    units: str | None = None,
    direction: Literal["both", "rising", "falling"] = "both",
    max_snapshot_gap: int | None = None,
) -> tuple[EvolutionEvent, ...]:
    """Locate threshold crossings between adjacent valid branch measurements.

    Parameters
    ----------
    table : StudyTable
        Recorded branch in snapshot order.
    label : str
        Comparable scalar column on that branch.
    threshold : scalar or unit string
        Finite boundary in column units or compatible units.
    units : str, optional
        Convert measured values to these units before comparison.
    direction : {'both', 'rising', 'falling'}
        Keep both transition directions by default.
    max_snapshot_gap : int, optional
        Largest permitted snapshot-number separation. Omit for no cut.

    Returns
    -------
    tuple of EvolutionEvent
        Chronological events anchored to the later sample with endpoint keys, values and original
        references. No crossing gives an empty tuple.

    See Also
    --------
    event_windows : Sample other columns relative to each anchor.

    Notes
    -----
    A rise requires x_before < threshold <= x_after. A fall reverses the endpoint roles.

    Values equal to the threshold are on the high side. A numeric threshold
    uses the requested column units. A unit-bearing threshold is converted.
    Missing or nonfinite observations break the sequence. An optional limit
    on snapshot number separation excludes widely spaced pairs. No event
    time is interpolated between observations.

    Examples
    --------
    The preloaded history_table contains masses 1, 3, 6, 3, 1 and
    3 Msol at snapshots 4, 6, 7, 8, 10 and 12.

    >>> from pynbodyext.properties import threshold_crossings
    >>> events = threshold_crossings(history_table, "M", "3 Msol")
    >>> assert [e.anchor[0] for e in events] == [6, 10, 12]
    >>> assert events[1].kind == "falling"
    """
    if direction not in ("both", "rising", "falling"):
        raise ValueError("direction must be 'both', 'rising' or 'falling'.")
    _, points, unit = _series(table, label, units, max_snapshot_gap)
    cut = quantity_value(threshold, unit, "threshold")
    events = []
    for a, b in pairwise(points):
        if a.value is None or b.value is None or _gap(a, b, max_snapshot_gap):
            continue
        high = b.reaches(cut, threshold)
        if a.reaches(cut, threshold) == high:
            continue
        kind = "rising" if high else "falling"
        if direction in ("both", kind):
            assert b.key is not None
            events.append(EvolutionEvent(kind, b.key, a.key, b.key, a.value, b.value, a.ref, b.ref, None))
    return tuple(events)


def _mass_ratios(keys: tuple[Key, ...], masses: Mapping[Key, Scalar] | None) -> tuple[float | None, ...]:
    def mass(key: Key) -> float | None:
        if masses is None or key not in masses:
            return None
        value = quantity_value(masses[key], "Msol", "progenitor mass")
        if value <= 0:
            raise ValueError("Progenitor mass must be positive.")
        return value

    primary = mass(keys[0])
    ratios = []
    for key in keys[1:]:
        secondary = mass(key) if key[0] == keys[0][0] else None
        ratio = None
        if primary is not None and secondary is not None:
            ratio = min(primary, secondary) / max(primary, secondary)
        ratios.append(ratio)
    return tuple(ratios)


def merger_changes(
    table: StudyTable,
    tree: SubLinkTree,
    label: str,
    *,
    before: int = 1,
    after: int = 0,
    units: str | None = None,
    masses: Mapping[Key, Scalar] | None = None,
    max_snapshot_gap: int | None = None,
) -> tuple[EvolutionEvent, ...]:
    """Compare a scalar across each recorded main-branch merger.

    Parameters
    ----------
    table : StudyTable
        Branch measurements in chronological order.
    tree : SubLinkTree
        Merger tree containing this branch.
    label : str
        Scalar measurement to compare.
    before : int, optional
        Links toward the main progenitor.
    after : int, optional
        Links toward descendants.
    units : str, optional
        Common measurement unit.
    masses : mapping, optional
        Direct progenitor masses indexed by output and subhalo.
    max_snapshot_gap : int or None, optional
        Maximum accepted step between outputs.

    Returns
    -------
    tuple of EvolutionEvent
        Changes and available mass ratios at recorded mergers.

    See Also
    --------
    event_windows : Sample neighbouring outputs.

    Notes
    -----
    Fractional change is (later − earlier) / earlier for a nonzero baseline.

    Offsets count recorded links from the common descendant. The default
    compares the main progenitor with that descendant. A missing point
    anywhere in the interval invalidates the change, retaining the event.
    Supply the same tree used to create the table. Bare trees have no
    project or revision metadata, so only branch coordinates can be checked.

    Optional direct progenitor masses are keyed by (snapshot, subhalo).
    Numbers are in Msol. Each same-snapshot pair reports smaller/larger
    mass relative to the main progenitor. Missing or asynchronous pairs
    have no ratio. These measurements use no peak-mass or time interpolation.

    Examples
    --------
    Take a branch history_table and its tree with M growing from
    3 to 6 Msol across the first merger.

    >>> from pynbodyext.properties import merger_changes
    >>> assert merger_changes(history_table, tree, "M")[0].fractional_change == 1
    """
    before = as_integer(before, "before")
    after = as_integer(after, "after", 0)
    axis, points, _ = _series(table, label, units, max_snapshot_gap)
    if getattr(tree, "database_id", table._definition.database_id) != table._definition.database_id:
        raise ValueError("Tree belongs to a different database.")
    if getattr(tree, "project", axis.project) != axis.project:
        raise ValueError("Tree project does not match the timeline.")
    if getattr(tree, "name", axis.name) != axis.name or getattr(tree, "revision", axis.revision) != axis.revision:
        raise ValueError("Tree name or revision does not match the timeline.")
    root = points[-1].key
    assert root is not None
    try:
        branch = tree.main_branch(root)
    except KeyError as exc:
        raise ValueError("Tree does not cover the recorded branch.") from exc
    if [node.key for node in reversed(branch)] != [point.key for point in points]:
        raise ValueError("Tree main branch does not match the recorded timeline.")

    events = []
    for index, node in enumerate(reversed(branch)):
        keys = tuple(progenitor.key for progenitor in tree.progenitors(node.key))
        if len(keys) < 2:
            continue
        start, end = index - before, index + after
        a = points[start] if start >= 0 else _OUTSIDE
        b = points[end] if end < len(points) else _OUTSIDE
        window = points[max(start, 0) : end + 1]
        reason = a.reason or b.reason or next((p.reason for p in window if p.reason), None)
        if reason is None and any(_gap(x, y, max_snapshot_gap) for x, y in pairwise(window)):
            reason = "snapshot_gap"
        events.append(
            EvolutionEvent(
                "merger",
                node.key,
                a.key,
                b.key,
                a.value,
                b.value,
                a.ref,
                b.ref,
                reason,
                keys,
                _mass_ratios(keys, masses),
            )
        )
    return tuple(events)
