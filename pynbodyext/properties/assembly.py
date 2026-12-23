"""Main-branch mass assembly and first entries on detached particle tracks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyCell, StudyTable
from pynbodyext.sublink import Key
from pynbodyext.util._integers import as_integer

from ._catalogue import _number
from .events import _series
from .trajectories import ParticleTrajectories

__all__ = ["AssemblyHistory", "FirstCrossing", "InfallHistory", "assembly_history", "first_infall"]


@dataclass(frozen=True, slots=True)
class FirstCrossing:
    """Last observation before the target is met and first detection.

    A resolved transition has two snapshots and no reason. An initial
    detection (left_censored) has only an upper bound. A complete series
    with no detection (right_censored) gives only a lower bound. A gap
    before detection may hide an earlier crossing, so only an observed
    upper bound can be retained. Receipts follow the same endpoint order.
    """

    snapshots: tuple[int | None, int | None]
    bounds_gyr: tuple[float | None, float | None]
    refs: tuple[SavedResultRef | None, SavedResultRef | None]
    reason: str | None


@dataclass(frozen=True, slots=True)
class AssemblyHistory:
    """First observed mass peak and the first attainment of a fraction of it.

    The peak uses available observations. coverage_reason identifies the
    first interruption anywhere on the branch, including after assembly.
    at_peak preserves each requested StudyCell with its original units,
    status and pinned receipt.
    """

    fraction: float
    assembly: FirstCrossing
    peak: Key | None
    peak_time_gyr: float | None
    peak_mass: SimArray | None
    peak_ref: SavedResultRef | None
    at_peak: dict[str, StudyCell]
    coverage_reason: str | None


@dataclass(frozen=True, slots=True)
class InfallHistory:
    """First observed entries at two nested radii for one particle query.

    tmax_k is the maximum sampled temperature before the outer entry.
    It and its coordinates are absent for an unresolved outer entry or
    when no eligible temperature was measured.
    """

    particle_id: int
    query_index: int
    outer: FirstCrossing
    inner: FirstCrossing
    delay_bounds_gyr: tuple[float, float] | None
    tmax_k: float | None
    tmax_snapshot: int | None
    tmax_time_gyr: float | None
    tmax_ref: SavedResultRef | None


@dataclass(frozen=True, slots=True)
class _Axis:
    snapshots: tuple[int, ...]
    times: np.ndarray
    refs: tuple[SavedResultRef | None, ...]
    reasons: tuple[str | None, ...]

    def first(self, hit: int | None, gap: int | None, reason: str | None) -> FirstCrossing:
        """Only gaps up to and including the candidate affect first attainment."""
        earlier = None
        if gap is not None and (hit is None or gap <= hit):
            status = reason
        elif hit is None:
            earlier, status = len(self.snapshots) - 1, "right_censored"
        elif hit == 0:
            status = "left_censored"
        else:
            earlier, status = hit - 1, None
        return FirstCrossing(
            (None if earlier is None else self.snapshots[earlier], None if hit is None else self.snapshots[hit]),
            (None if earlier is None else float(self.times[earlier]), None if hit is None else float(self.times[hit])),
            (None if earlier is None else self.refs[earlier], None if hit is None else self.refs[hit]),
            status,
        )


def _measurement(value: float, unit: str, name: str) -> float:
    # Coercion to a plain ndarray would discard a catalogue's missing-value mask.
    if np.ma.is_masked(value):
        raise ValueError(f"{name} cannot be masked.")
    return _number(value, unit, name)


def _coordinates(
    snapshots: tuple[int, ...], reasons: Sequence[str | None], values: Mapping[int, float], unit: str, name: str
) -> np.ndarray:
    out = np.full(len(snapshots), np.nan)
    for i, snap in enumerate(snapshots):
        if snap in values:
            out[i] = _measurement(values[snap], unit, name)
        elif reasons[i] is None:
            raise ValueError(f"{name} missing for snapshot {snap}.")
    return out


def _axis(
    snapshots: tuple[int, ...],
    reasons: Sequence[str | None],
    refs: tuple[SavedResultRef | None, ...],
    times_gyr: Mapping[int, float],
    max_snapshot_gap: int | None,
) -> _Axis:
    if not isinstance(times_gyr, Mapping):
        raise ValueError("times_gyr must map snapshots to physical times.")
    times = _coordinates(snapshots, reasons, times_gyr, "Gyr", "times_gyr")
    valid = times[np.isfinite(times)]
    if np.any(valid < 0) or np.any(valid[1:] <= valid[:-1]):
        raise ValueError("times_gyr must be nonnegative and strictly increasing.")
    breaks = list(reasons)
    if max_snapshot_gap is not None:
        limit = as_integer(max_snapshot_gap, "max_snapshot_gap")
        for i in range(1, len(snapshots)):
            if snapshots[i] - snapshots[i - 1] > limit and breaks[i] is None:
                breaks[i] = "snapshot_gap"
    return _Axis(snapshots, times, refs, tuple(breaks))


def assembly_history(
    table: StudyTable,
    label: str,
    *,
    times_gyr: Mapping[int, float],
    fraction: float = 0.5,
    at_peak: Sequence[str] = (),
    max_snapshot_gap: int | None = 1,
) -> AssemblyHistory:
    """Bracket the first time the main branch reaches a fraction of its observed peak mass.

    Supply a scalar mass column and cosmic times by snapshot in Gyr.
    The target fraction lies in (0, 1]. Ties use the earliest measurement.
    Missing observations and snapshot gaps flag incomplete coverage. Set
    max_snapshot_gap=None to compare all adjacent recorded outputs. Times
    can be omitted at missing measurements. No interpolation is performed.

    This measures mass assembled on the branch, including accreted mass.
    The formation times of the member stars are a separate observable.
    """
    fraction = _measurement(fraction, "1", "fraction")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must lie in (0, 1].")
    if isinstance(at_peak, str):
        raise ValueError("at_peak must be a sequence of column names.")
    for name in at_peak:
        if name not in table.calculations:
            raise KeyError(name)
    timeline, points, _ = _series(table, label, "Msol", max_snapshot_gap)
    snapshots = tuple(snap for snap, _, _ in reversed(timeline.points))
    axis = _axis(snapshots, [p.reason for p in points], tuple(p.ref for p in points), times_gyr, max_snapshot_gap)
    gap = next((i for i, reason in enumerate(axis.reasons) if reason), None)
    coverage = axis.reasons[gap] if gap is not None else None
    mass = np.array([np.nan if p.value is None else float(p.value) for p in points])
    if np.any(mass < 0):
        raise ValueError("Assembly requires nonnegative masses.")
    if not np.any(np.isfinite(mass)):
        unavailable = FirstCrossing((None, None), (None, None), (None, None), coverage or "missing")
        return AssemblyHistory(fraction, unavailable, None, None, None, None, {}, coverage)
    peak = int(np.nanargmax(mass))
    key = points[peak].key
    assert key is not None
    if mass[peak] == 0:
        event = FirstCrossing((None, None), (None, None), (None, None), "zero_peak")
    else:
        hit = int(np.argmax(mass / mass[peak] >= fraction))
        event = axis.first(hit, gap, coverage)
    return AssemblyHistory(
        fraction,
        event,
        key,
        float(axis.times[peak]),
        SimArray(mass[peak], "Msol"),
        axis.refs[peak],
        {name: timeline.cell(key, name) for name in at_peak},
        coverage,
    )


def _field(tracks: ParticleTrajectories, name: str, unit: str) -> np.ndarray:
    values = tracks.fields[name]
    data = np.asarray(values, dtype=float) * values.units.ratio(unit)
    if data.shape != tracks.present.shape or np.any(tracks.present & (~np.isfinite(data) | (data < 0))):
        raise ValueError(f"{name} must contain finite nonnegative measurements.")
    return data


def _first_index(mask: np.ndarray) -> np.ndarray:
    """Index of each query's first True, with one past the final frame for absent hits."""
    first = np.argmax(mask, axis=0)
    first[~np.any(mask, axis=0)] = len(mask)
    return first


def first_infall(
    tracks: ParticleTrajectories,
    radius_kpc: float | Mapping[int, float],
    *,
    times_gyr: Mapping[int, float],
    inner_fraction: float = 0.15,
    temperature_field: str | None = None,
    sfr_field: str | None = None,
    max_snapshot_gap: int | None = 1,
) -> tuple[InfallHistory, ...]:
    """Bracket first entries inside a spherical aperture and its inner fraction.

    Pass tracks measured in the same halo frame, physical times by snapshot
    in Gyr, and a constant radius or one radius per snapshot in kpc. The
    inner radius is inner_fraction times the outer radius at each frame.
    An exact boundary is outside. Boundary growth can itself cause an entry.
    Bounds on the delay assume no unobserved crossing and return between
    adjacent samples. A missing particle or an excessive snapshot gap before
    either detection prevents measuring the delay. Set max_snapshot_gap=None
    to accept any spacing of adjacent recorded outputs.

    To measure thermal history, sample a temperature in physical units with
    ParticleSample and name that field here. Only frames strictly before
    the first inside sample are eligible. Supplying a star formation rate
    field excludes samples with a positive rate. Temperature ties use the
    earliest frame. Results preserve the query order, including repetitions.
    """
    fraction = _measurement(inner_fraction, "1", "inner_fraction")
    if not 0 < fraction < 1:
        raise ValueError("inner_fraction must lie in (0, 1).")
    snaps = tracks.snapshots
    axis = _axis(snaps, tracks.reasons, tracks.refs, times_gyr, max_snapshot_gap)
    if isinstance(radius_kpc, Mapping):
        radii = _coordinates(snaps, tracks.reasons, radius_kpc, "kpc", "radius_kpc")
    else:
        radii = np.full(len(snaps), _measurement(radius_kpc, "kpc", "radius_kpc"))
    if np.any(radii <= 0):
        raise ValueError("radius_kpc must be positive.")
    temp = None
    if temperature_field is not None:
        temp = _field(tracks, temperature_field, "K")
        if sfr_field is not None:
            temp[_field(tracks, sfr_field, "Msol yr^-1") > 0] = np.nan
    elif sfr_field is not None:
        raise ValueError("sfr_field requires temperature_field.")

    # Convert each aperture once, in the same direction as position.convert_units.
    # Converting a position back to kpc can move an exact boundary inward by an ulp.
    radii *= units.kpc.ratio(tracks.position.units)
    distance = np.hypot.reduce(np.asarray(tracks.position, dtype=float), axis=-1)
    if not np.isfinite(distance[tracks.present]).all():
        raise ValueError("Observed distances must be finite.")
    gaps = _first_index(~tracks.present | np.array([reason is not None for reason in axis.reasons])[:, None])
    outer_hits = _first_index(tracks.present & (distance < radii[:, None]))
    inner_hits = _first_index(tracks.present & (distance < (radii * fraction)[:, None]))
    result = []
    for row, particle_id in enumerate(tracks.ids):
        gap = int(gaps[row]) if gaps[row] < len(snaps) else None
        reason = (axis.reasons[gap] or "particle_missing") if gap is not None else None
        i = int(outer_hits[row]) if outer_hits[row] < len(snaps) else None
        j = int(inner_hits[row]) if inner_hits[row] < len(snaps) else None
        outer = axis.first(i, gap, reason)
        inner = axis.first(j, gap, reason)
        delay = None
        if i is not None and j is not None and outer.reason is None and inner.reason is None:
            lower = max(0.0, float(axis.times[j - 1] - axis.times[i]))
            delay = (lower, float(axis.times[j] - axis.times[i - 1]))

        tmax = snap = time = ref = None
        if temp is not None and outer.reason is None and i is not None and np.isfinite(temp[:i, row]).any():
            k = int(np.nanargmax(temp[:i, row]))
            tmax, snap, time, ref = float(temp[k, row]), snaps[k], float(axis.times[k]), tracks.refs[k]
        result.append(InfallHistory(particle_id, row, outer, inner, delay, tmax, snap, time, ref))
    return tuple(result)
