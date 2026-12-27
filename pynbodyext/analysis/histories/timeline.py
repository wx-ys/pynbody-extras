"""Projection, physical coordinates and coverage of measured snapshot series."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels.catalogue import quantity_value
from pynbodyext.util._integers import as_integer, is_integer


def timeline_values(
    source: StudyTable | Mapping[int, dict[str, Any] | None], label: str | None, *, allow_empty: bool = False
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, SavedResultRef | None]]:
    """Project stored observations or explicit gaps without loading new samples."""
    reasons: dict[int, str] = {}
    refs: dict[int, SavedResultRef | None] = {}
    frames: dict[int, dict[str, Any]] = {}
    if isinstance(source, StudyTable):
        axis = source.timeline
        if axis is None or label is None:
            raise ValueError("A StudyTable requires a branch timeline and column label.")
        for (snap, _), cell in axis.cells_for_label(label).items():
            if cell.has_value:
                frames[snap] = cell.value
                refs[snap] = cell.ref
            else:
                reasons[snap] = cell.reason or cell.status
    else:
        if label is not None or not isinstance(source, Mapping):
            raise ValueError("Provide a snapshot mapping without a column label.")
        for snap, frame in source.items():
            if not is_integer(snap, 0):
                raise ValueError("Snapshot numbers must be nonnegative integers.")
            if frame is None:
                reasons[int(snap)] = "missing"
            else:
                frames[int(snap)] = frame
    if not frames and not allow_empty:
        raise ValueError("At least one sample is required to construct trajectories.")
    return frames, reasons, refs


@dataclass(frozen=True, slots=True)
class SnapshotAxis:
    """Measured epochs with a break marked at the right end of a long interval."""

    snapshots: tuple[int, ...]
    times: np.ndarray
    refs: tuple[SavedResultRef | None, ...]
    reasons: tuple[str | None, ...]


def coordinates(
    snapshots: tuple[int, ...], reasons: Sequence[str | None], values: Mapping[int, float] | float, unit: str, name: str
) -> np.ndarray:
    """Expand a physical scalar or a mapping that may omit only missing frames."""
    if not isinstance(values, Mapping):
        return np.full(len(snapshots), quantity_value(values, unit, name))
    out = np.full(len(snapshots), np.nan)
    for i, snap in enumerate(snapshots):
        if snap in values:
            out[i] = quantity_value(values[snap], unit, name)
        elif reasons[i] is None:
            raise ValueError(f"{name} missing for snapshot {snap}.")
    return out


def lengths_kpc(
    snapshots: tuple[int, ...], reasons: Sequence[str | None], values: Mapping[int, float] | float, name: str
) -> np.ndarray:
    """Read positive apertures, coverage limits or physical periods in kpc."""
    lengths = coordinates(snapshots, reasons, values, "kpc", name)
    if np.any(lengths <= 0):
        raise ValueError(f"{name} must be positive.")
    return lengths


def clock_gyr(snapshots: tuple[int, ...], reasons: Sequence[str | None], times_gyr: Mapping[int, float]) -> np.ndarray:
    """Require increasing times. A duration alone can use a relative clock."""
    if not isinstance(times_gyr, Mapping):
        raise ValueError("times_gyr must map snapshots to physical times.")
    times = coordinates(snapshots, reasons, times_gyr, "Gyr", "times_gyr")
    valid = times[np.isfinite(times)]
    if np.any(valid[1:] <= valid[:-1]):
        raise ValueError("times_gyr must be strictly increasing.")
    return times


def coverage_breaks(
    snapshots: tuple[int, ...], reasons: Sequence[str | None], max_snapshot_gap: int | None
) -> tuple[str | None, ...]:
    """Mark the right end of each excessive gap without replacing frame reasons."""
    breaks = list(reasons)
    if max_snapshot_gap is not None:
        limit = as_integer(max_snapshot_gap, "max_snapshot_gap")
        for i in range(1, len(snapshots)):
            if int(snapshots[i]) - int(snapshots[i - 1]) > limit and breaks[i] is None:
                breaks[i] = "snapshot_gap"
    return tuple(breaks)


def snapshot_axis(
    snapshots: tuple[int, ...],
    reasons: Sequence[str | None],
    refs: tuple[SavedResultRef | None, ...],
    times_gyr: Mapping[int, float],
    max_snapshot_gap: int | None,
) -> SnapshotAxis:
    """Use nonnegative cosmic times and keep every missing epoch explicit."""
    times = clock_gyr(snapshots, reasons, times_gyr)
    if np.any(times < 0):
        raise ValueError("times_gyr must be nonnegative.")
    return SnapshotAxis(snapshots, times, refs, coverage_breaks(snapshots, reasons, max_snapshot_gap))
