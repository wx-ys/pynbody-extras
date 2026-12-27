"""Collect detached epoch values, gap reasons and receipts for history analyses."""

from collections.abc import Mapping
from typing import Any

from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.util._integers import is_integer


def _observations(
    source: StudyTable | Mapping[int, dict[str, Any] | None], label: str | None
) -> tuple[dict[int, dict[str, Any]], dict[int, str], dict[int, SavedResultRef | None]]:
    reasons: dict[int, str] = {}
    refs: dict[int, SavedResultRef | None] = {}
    frames: dict[int, dict[str, Any]] = {}
    if isinstance(source, StudyTable):
        axis = source.timeline
        if axis is None or label is None:
            raise ValueError("A StudyTable requires a branch timeline and column label.")
        for (snap, _), cell in axis._cells_for_label(label).items():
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
    return frames, reasons, refs
