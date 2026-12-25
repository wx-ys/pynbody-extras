"""Main-branch mass assembly and first entries on detached particle tracks."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef, StudyCell, StudyTable
from pynbodyext.properties._catalogue import _number
from pynbodyext.sublink import Key
from pynbodyext.util._integers import as_integer
from pynbodyext.util._module_aliases import legacy_names as _legacy_names

from .events import _series
from .trajectories import ParticleTrajectories

__all__ = ["AssemblyHistory", "FirstCrossing", "InfallHistory", "assembly_history", "first_infall"]


@dataclass(frozen=True, slots=True)
class FirstCrossing:
    """Last observation before the target is met and first detection.

    Attributes
    ----------
    snapshots : tuple
        Lower and upper snapshot numbers, None for each unavailable bound.
    bounds_gyr : tuple
        Matching cosmic times in Gyr with the same missing endpoints.
    refs : tuple
        Original result receipts at the bounds, None where unavailable.
    reason : str or None
        Censoring or missing observation that prevents a resolved bracket.

    See Also
    --------
    assembly_history : Bracket the first mass threshold.
    first_infall : Bracket the first inward aperture crossing.

    Notes
    -----
    Treat each finite time as an observation endpoint. Two endpoints constrain an interval
    without determining a crossing instant.

    A resolved transition has two snapshots and no reason. An initial
    detection (left_censored) has only an upper bound. A complete series
    with no detection (right_censored) gives only a lower bound. A gap
    before detection may hide an earlier crossing, so only an observed
    upper bound can be retained. Receipts follow the same endpoint order.

    Examples
    --------
    Take a branch table named branch with masses M of 1, 3, 6, 6, 1 Msol
    at outputs 1 through 5, with their cosmic time mapping times.

    >>> from pynbodyext.properties import assembly_history
    >>> crossing = assembly_history(branch, "M", times_gyr=times, fraction=0.1).assembly
    >>> assert crossing.snapshots == (None, 1) and crossing.reason == "left_censored"
    """

    snapshots: tuple[int | None, int | None]
    bounds_gyr: tuple[float | None, float | None]
    refs: tuple[SavedResultRef | None, SavedResultRef | None]
    reason: str | None


@dataclass(frozen=True, slots=True)
class AssemblyHistory:
    """First observed mass peak and the first attainment of a fraction of it.

    Attributes
    ----------
    fraction : float
        Requested fraction of peak mass.
    assembly : FirstCrossing
        First attainment of the target mass, with censoring status.
    peak : tuple or None
        Snapshot and catalogue subhalo at the observed peak if available.
    peak_time_gyr : float or None
        Cosmic time at peak in Gyr.
    peak_mass : SimArray or None
        Largest observed mass in Msol.
    peak_ref : SavedResultRef or None
        Receipt for the peak mass measurement.
    at_peak : dict
        Requested study cells by label at the peak.
    coverage_reason : str or None
        First coverage issue on the branch, absent for complete coverage.

    See Also
    --------
    assembly_history : Measure the peak and threshold on a detached branch.

    Notes
    -----
    The reference mass is the largest observed value. Stripping can leave the final mass well
    below the reference.

    The peak uses available observations. coverage_reason identifies the
    first interruption anywhere on the branch, including after assembly.
    at_peak preserves each requested StudyCell with its original units,
    status and pinned receipt.

    Examples
    --------
    Take a branch table named branch with masses M of 1, 3, 6, 6, 1 Msol
    at outputs 1 through 5, with their cosmic time mapping times.

    >>> from pynbodyext.properties import assembly_history
    >>> history = assembly_history(branch, "M", times_gyr=times)
    >>> assert float(history.peak_mass) == 6 and history.peak[0] == 3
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

    Attributes
    ----------
    particle_id : int
        Identifier of the tracked particle.
    query_index : int
        Zero-based row in the query, distinguishing repeated IDs.
    outer : FirstCrossing
        First outer aperture entry.
    inner : FirstCrossing
        First entry into the smaller aperture.
    delay_bounds_gyr : tuple or None
        Lower and upper transit times in Gyr when both entries are resolved.
    tmax_k : float or None
        Eligible pre-entry temperature maximum in K.
    tmax_snapshot : int or None
        Snapshot of that maximum.
    tmax_time_gyr : float or None
        Cosmic time at that maximum in Gyr.
    tmax_ref : SavedResultRef or None
        Pinned receipt for the hottest eligible sample, if available.

    See Also
    --------
    first_infall : Search particle tracks for the two entries.

    Notes
    -----
    First entry uses a strict radius cut, so a sample exactly on a surface can supply the
    outside endpoint.

    tmax_k is the maximum sampled temperature before the outer entry.
    It and its coordinates are absent for an unresolved outer entry or
    when no eligible temperature was measured.

    Examples
    --------
    Use tracks named infall with first-query radii 10, 8, 4, 3, 2 kpc
    at snapshots 1 to 5 and corresponding times in the mapping times.

    >>> from pynbodyext.properties import first_infall
    >>> record = first_infall(infall, 10, times_gyr=times, inner_fraction=0.5)[0]
    >>> assert record.delay_bounds_gyr[0] == 0 and record.tmax_k is None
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

    Parameters
    ----------
    table : StudyTable
        Detached branch with chronological snapshot numbers.
    label : str
        Column containing comparable scalar masses.
    times_gyr : mapping
        Snapshot numbers to increasing cosmic times in Gyr.
    fraction : float
        Fraction of the observed maximum in (0, 1], default 0.5.
    at_peak : sequence of str, optional
        Additional columns whose cells to retain at the earliest maximum.
    max_snapshot_gap : int or None
        Largest allowed separation of successive snapshot numbers, default one.

    Returns
    -------
    AssemblyHistory
        Observed peak key, mass and cosmic time, first assembly bracket, coverage reason and
        retained cells. A censored bracket can lack an endpoint.

    See Also
    --------
    threshold_crossings : Test a fixed scalar threshold along the same branch.

    Notes
    -----
    Find the earliest measured M(t) >= fraction * max(M). A gap can hide both an earlier
    crossing and a larger peak.

    Supply a scalar mass column and cosmic times by snapshot in Gyr.
    The target fraction lies in (0, 1]. Ties use the earliest measurement.
    Missing observations and snapshot gaps flag incomplete coverage. Set
    max_snapshot_gap=None to compare all adjacent recorded outputs. Times
    can be omitted at missing measurements. No interpolation is performed.

    This measures mass assembled on the branch, including accreted mass.
    The formation times of the member stars are a separate observable.

    Examples
    --------
    Use a preloaded branch with masses 1, 3, 6, 6, 1 Msol at snapshots
    1 through 5 and a matching cosmic time mapping called times.

    >>> from pynbodyext.properties import assembly_history
    >>> result = assembly_history(branch, "M", times_gyr=times)
    >>> assert result.peak[0] == 3
    >>> assert result.assembly.snapshots == (1, 2)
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

    Parameters
    ----------
    tracks : ParticleTrajectories
        Halo-centred samples from particle_trajectories in snapshot order.
    radius_kpc : float or mapping
        Positive physical outer radius in kpc, fixed or keyed by snapshot number.
    times_gyr : mapping
        Snapshot numbers to nonnegative, strictly increasing cosmic ages in Gyr.
    inner_fraction : float, optional
        Ratio of inner to outer aperture radius in (0, 1), default 0.15.
    temperature_field : str, optional
        Track field used for peak temperature in K.
    sfr_field : str, optional
        Star formation rate in Msol yr^-1 used to exclude active samples
        from the temperature maximum. Requires temperature_field.
    max_snapshot_gap : int or None, optional
        Largest permitted snapshot number increment, default 1.

    Returns
    -------
    tuple of InfallHistory
        One record per query, retaining repeats. Read ``particle_id`` and
        zero-based ``query_index`` to identify the row. Both ``outer`` and
        ``inner`` are FirstCrossing records. For example, ``outer.bounds_gyr``
        gives the lower and upper cosmic ages in Gyr, ``outer.snapshots`` the
        matching snapshot numbers and ``outer.refs`` the original saved result
        references. Unavailable endpoints or receipts are None. Check
        ``outer.reason`` and ``inner.reason`` separately before using the bounds.

        ``delay_bounds_gyr`` gives the minimum and maximum transit times in
        Gyr, or None unless both entries are resolved. The optional pre-entry
        peak has ``tmax_k`` (K), ``tmax_snapshot``, ``tmax_time_gyr`` (Gyr)
        and ``tmax_ref`` (saved reference if available). All four are None
        without a resolved outer entry and an eligible temperature.

    See Also
    --------
    particle_trajectories : Assemble the ordered frames.

    Notes
    -----
    For ``tracks = particle_trajectories(frames)``, use integer snapshot
    numbers from ``tracks.snapshots`` as keys in ``frames``, ``times_gyr``
    and any ``radius_kpc`` mapping. Each ``frames[snap]`` is a ParticleSample
    value for the same ordered ID query in the same halo frame, or None
    for a missing output. Supply time and radius for every sampled frame,
    even if a particular ID is absent. Coordinates may be omitted for a
    missing output. Only a StudyTable source can supply saved references.

    Test r(t) < R(t) at the outer radius and at inner_fraction times that
    radius. Equality is outside. Boundary growth alone can cause entry.
    A resolved crossing has ``reason=None`` and spans the last outside and
    first inside samples without interpolation. With continuous coverage,
    ``left_censored`` means already inside at the start (upper bound only)
    and ``right_censored`` means never seen inside (lower bound only).

    The first interruption up to and including detection removes the lower
    bound. The upper bound survives only if entry was observed. Read
    ``missing`` for an explicit None frame, ``particle_missing`` for an
    absent ID, ``snapshot_gap`` for excessive snapshot spacing, or the
    original StudyTable cell reason or status. Setting max_snapshot_gap=None
    permits arbitrary spacing but does not repair missing samples.

    For resolved outer and inner intervals (a, b) and (c, d), the delay
    lies between max(0, c - b) and d - a, assuming no unseen crossing
    and return between outputs.

    To measure thermal history, sample a temperature in physical units with
    ParticleSample and name that field here. Only frames strictly before
    the first inside sample are eligible. Supplying a star formation rate
    field excludes samples with a positive rate. Temperature ties use the
    earliest frame.

    Examples
    --------
    Use tracks named infall at radii 10, 8, 4, 3, 2 kpc at outputs 1 to 5
    and their cosmic times in the mapping times.

    >>> from pynbodyext.properties import first_infall
    >>> e = first_infall(infall, 10, times_gyr=times, inner_fraction=0.5)[0]
    >>> assert e.outer.snapshots == (1, 2) and e.inner.snapshots == (2, 3)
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


_legacy_names(__name__)
