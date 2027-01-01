"""Stellar identity and independent formation clocks shared by detached histories."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from pynbodyext.analysis.histories.timeline import SnapshotAxis, coordinates, snapshot_axis
from pynbodyext.analysis.stellar_features import (
    check_birth_values,
    check_shared_births,
    formation_boundary,
    formation_coordinates,
)
from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.util.arrays import match_ids


def stellar_clock(
    frames: Mapping[int, Any],
    gaps: Mapping[int, str],
    refs: Mapping[int, SavedResultRef | None],
    times_gyr: Mapping[int, float],
    scale_factors: Mapping[int, float] | None,
    max_snapshot_gap: int | None,
) -> tuple[SnapshotAxis, np.ndarray | None]:
    """Use the full ordered timeline, including gaps and their original receipts."""
    snapshots = tuple(sorted(frames.keys() | gaps.keys()))
    axis = snapshot_axis(
        snapshots,
        tuple(gaps.get(s) for s in snapshots),
        tuple(refs.get(s) for s in snapshots),
        times_gyr,
        max_snapshot_gap,
    )
    scales = None
    if scale_factors is not None:
        if not isinstance(scale_factors, Mapping):
            raise ValueError("scale_factors must be a mapping.")
        scales = coordinates(snapshots, tuple(gaps.get(s) for s in snapshots), scale_factors, "1", "scale_factors")
        if (scales <= 0).any() or (np.diff(scales[np.isfinite(scales)]) <= 0).any():
            raise ValueError("scale_factors must be positive and strictly increasing.")
    return axis, scales


def formation_dates(f: Mapping[str, Any], time: float, scale: float | None) -> np.ndarray | None:
    """Validate formation coordinates at the stored precision of each stellar frame."""
    if f["formation"] is None:
        return None
    if f["formation_kind"] not in ("time", "scale_factor") or not hasattr(f["formation"], "in_units"):
        raise ValueError("Supply a formation time or scale factor with units.")
    physical = f["formation_kind"] == "time"
    upper = time if physical else scale
    if upper is None:
        raise ValueError("Supply scale_factors for formation scale coordinates.")
    values = formation_coordinates(f)
    upper = formation_boundary(f, upper)
    if (
        values.shape != (len(f["ids"]),)
        or np.ma.is_masked(f["formation"])
        or not np.isfinite(values).all()
        or (values <= 0).any()
        or (values > upper).any()
    ):
        raise ValueError("Invalid formation coordinates or birth after the observed epoch.")
    return values


def check_birth_history(samples: tuple[Mapping[str, Any], ...]) -> None:
    """Check reappearing stars against their earliest observation, even after a missing date or ID."""
    if len({s["id_field"] for s in samples}) > 1:
        raise ValueError("Use a common stellar ID field.")
    clocks = {s["formation_kind"] for s in samples if s["formation"] is not None}
    if not clocks:
        return
    # Signed negatives and large unsigned IDs cannot share an integer dtype.
    for negative in (False, True):
        keys = [s["ids"] for s in samples]
        if negative and not any((k < 0).any() for k in keys):
            continue
        masks = [(k < 0) if negative else (k >= 0) for k in keys]
        union = np.unique(np.concatenate([k[m].astype(np.uint64) for k, m in zip(keys, masks, strict=True)]))
        first = np.full(len(union), len(samples), dtype=np.intp)
        interval = np.full(len(union), -1, dtype=np.intp)
        recorded = {kind: (np.full(len(union), np.nan), np.zeros(len(union), bool)) for kind in clocks}
        for i, (s, mask) in enumerate(zip(samples, masks, strict=True)):
            slot = np.searchsorted(union, s["ids"][mask].astype(np.uint64))
            first[slot] = np.minimum(first[slot], i)
            if s["formation"] is not None:
                _check_dates(samples, s, mask, first[slot], slot, interval, *recorded[s["formation_kind"]])


def _check_dates(
    samples: tuple[Mapping[str, Any], ...],
    sample: Mapping[str, Any],
    mask: np.ndarray,
    first: np.ndarray,
    slot: np.ndarray,
    interval: np.ndarray,
    dates: np.ndarray,
    single: np.ndarray,
) -> None:
    time = sample["formation_kind"] == "time"
    key = "time_gyr" if time else "scale_factor"
    clock = np.array([formation_boundary(sample, s[key]) for s in samples])
    value = formation_coordinates(sample)[mask]
    if (value > clock[first]).any():
        raise ValueError("A shared ID cannot have formed after its earlier observation.")
    rounded = sample.get("formation_single_scale") is not None or sample["formation"].dtype == np.float32
    old = dates[slot]
    seen = np.isfinite(old)
    check_birth_values(old[seen], value[seen], single[slot[seen]] | rounded)
    # Different clocks need not share a cosmology. They must still imply
    # the same (previous, current] interval on the observed timeline.
    current = np.searchsorted(clock, value, side="left")
    if ((interval[slot] >= 0) & (interval[slot] != current)).any():
        raise ValueError("Inconsistent formation interval for a shared ID.")
    interval[slot] = current
    # Prefer higher precision if it becomes available at a later epoch.
    update = ~seen | (single[slot] & (not rounded))
    dates[slot[update]] = value[update]
    single[slot[update]] = rounded


def stellar_pairs(
    left: Mapping[str, Any], right: Mapping[str, Any], born: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Match integer keys and distinguish a dated birth from entry into the selection."""
    i, j = match_ids(left["ids"], right["ids"])
    missing = np.ones(len(left["ids"]), dtype=bool)
    missing[i] = False
    entered = np.ones(len(right["ids"]), dtype=bool)
    entered[j] = False
    if born is not None and born[j].any():
        raise ValueError("A shared ID cannot have formed after its earlier observation.")
    check_shared_births(left, right, i, j)
    newborn = entered & born if born is not None else np.zeros(len(right["ids"]), dtype=bool)
    entered &= ~newborn
    return i, j, missing, entered, newborn
