"""Scalar changes on a detached main branch, in chronological order."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal, TypeAlias

import numpy as np
from pynbody import units as pu
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable, TimelineView
from pynbodyext.sublink import Key, SubLinkTree

__all__ = ["EvolutionEvent", "merger_changes", "threshold_crossings"]

Scalar: TypeAlias = SimArray | float


@dataclass(frozen=True, slots=True)
class EvolutionEvent:
    """A recorded transition with its endpoints and original result receipts.

    The anchor is the first descendant for mergers and the second point
    for threshold crossings. A reason indicates an incomplete comparison.
    Each mass ratio corresponds to one progenitor after the first one.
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
        """Later minus earlier, in the column's selected units."""
        if self.reason is not None or self.before is None or self.after is None:
            return None
        return self.after - self.before

    @property
    def fractional_change(self) -> float | None:
        """Signed difference divided by the earlier value, undefined at zero."""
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


_OUTSIDE = _Point(None, None, None, "outside_branch")


def _integer(value: int, minimum: int, name: str) -> int:
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _series(
    table: StudyTable, label: str, units: str | None, max_snapshot_gap: int | None
) -> tuple[TimelineView, list[_Point], Any]:
    axis = table.timeline
    if axis is None:
        raise ValueError("A StudyTable with a branch timeline is required.")
    if max_snapshot_gap is not None:
        _integer(max_snapshot_gap, 1, "max_snapshot_gap")
    column = axis.column(label, units=units)
    if column.dtype.kind not in "iuf":
        raise ValueError("Expected a real scalar column.")
    unit = getattr(column, "units", None)
    cells = axis._cells_for_label(label)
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
            points.append(_Point(key, value, cell.ref, None))
    points.reverse()
    return axis, points, unit


def _number(value: Any, unit: Any, name: str) -> float:
    """Bare numbers use the selected unit. Convert quantities before comparing."""
    try:
        if isinstance(value, str):
            value = pu.Unit(value)
        if pu.has_units(value) or pu.is_unit(value):
            if unit is None:
                raise ValueError(f"{name} has units but the column is unitless.")
            value = value.in_units(unit)
    except (pu.UnitsException, KeyError) as exc:
        raise ValueError(f"Incompatible {name} units.") from exc
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(raw)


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

    Values equal to the threshold are on the high side. A numeric threshold
    uses the requested column units. A unit-bearing threshold is converted.
    Missing or nonfinite observations break the sequence. An optional limit
    on snapshot number separation excludes widely spaced pairs. No event
    time is interpolated between observations.
    """
    if direction not in ("both", "rising", "falling"):
        raise ValueError("direction must be 'both', 'rising' or 'falling'.")
    _, points, unit = _series(table, label, units, max_snapshot_gap)
    cut = _number(threshold, unit, "threshold")
    events = []
    for a, b in pairwise(points):
        if a.value is None or b.value is None or _gap(a, b, max_snapshot_gap):
            continue
        high = float(b.value) >= cut
        if (float(a.value) >= cut) == high:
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
        value = _number(masses[key], "Msol", "progenitor mass")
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

    Offsets count recorded links from the common descendant. The default
    compares the main progenitor with that descendant. A missing point
    anywhere in the interval invalidates the change, retaining the event.
    Supply the same tree used to create the table. Bare trees have no
    project or revision metadata, so only branch coordinates can be checked.

    Optional direct progenitor masses are keyed by (snapshot, subhalo).
    Numbers are in Msol. Each same-snapshot pair reports smaller/larger
    mass relative to the main progenitor. Missing or asynchronous pairs
    have no ratio. These measurements use no peak-mass or time interpolation.
    """
    before = _integer(before, 1, "before")
    after = _integer(after, 0, "after")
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
