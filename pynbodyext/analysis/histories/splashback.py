"""Reconstruct first orbital passages and particle populations on detached histories."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.study.table import SavedResultRef
from pynbodyext.kernels._passages import PHASES, passages
from pynbodyext.kernels.catalogue import _array, _number
from pynbodyext.kernels.neighbourhood import minimum_image
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import _id_array, match_ids

from .assembly import _axis, _coordinates
from .trajectories import ParticleTrajectories

__all__ = ["SplashbackEvents", "splashback_events"]


@dataclass(frozen=True, slots=True, eq=False)
class SplashbackEvents:
    """First pericentre and subsequent first apocentre evidence by particle query.

    Attributes
    ----------
    snapshots, ids : tuple of int
        Chronological output numbers and original query IDs, including repeats.
    id_field : str
        ID namespace of the tracked particles.
    refs, frame_reasons : tuple
        Saved references and coverage interruptions by output.
    times_gyr, radius_kpc : ndarray
        Physical ages and reference radii in output order.
    centers_kpc, boxsize_kpc, coverage_kpc : ndarray
        Physical origins (outputs, 3), cubic periods (NaN for isolated data)
        and usable radial limits (infinity if unbounded).
    velocity_frame : str or None
        Explicit velocity convention, or None for position-only turns.
    center_velocities_kms, hubble_kms_mpc : ndarray or None
        Applied reference velocities and expansion rates where requested.
    max_snapshot_gap, max_step_gyr : int or float or None
        Limits on output spacing and elapsed time, None if unchecked.
    min_excursion, max_pericentre_cos : float or None
        Applied radial and angular thresholds.
    pericentre_span, apocentre_span : SimArray
        Largest sampled radial offset from each turn to its bracket ends
        in kpc. A sampling diagnostic with no confidence interpretation.
    entry_bracket, pericentre_bracket, apocentre_bracket : ndarray
        Snapshot pairs by query, with -1 at unavailable endpoints.
    pericentre_time, apocentre_time : SimArray
        Estimated ages in Gyr, NaN where unresolved.
    pericentre_radius, apocentre_radius : SimArray
        Estimated physical distances in kpc, NaN where unresolved.
    pericentre_sampled, apocentre_sampled : ndarray
        Boolean flags for a sampled radius at a tie or an invalid quadratic vertex.
    pericentre_cos : ndarray
        Minimum cosine to the pre-entry direction around the turn.
    direction : ndarray
        Interpolated unit apocentre vectors (queries, 3), NaN where unavailable.
    phase : ndarray
        Compact codes by output and query. Use masks for the named populations.
    reasons : ndarray
        First obstruction by query, None for a resolved first apocentre.
    warnings : tuple
        Unverified sampling assumptions and repeated-query diagnostics.

    See Also
    --------
    splashback_events : Measure the turns in a physical frame.
    splashback_radius : Estimate the radius distribution near one output.

    Notes
    -----
    A confirmed pericentre gives positive orbiting evidence even if the
    apocentre is never observed. A missing pericentre alone cannot establish
    first infall. A finite track cannot establish the absence of earlier orbits.

    Examples
    --------
    For preloaded tracks, a radius in kpc and a cosmic age mapping,

    >>> from pynbodyext.properties import splashback_events
    >>> events = splashback_events(tracks, radius, times_gyr=ages)
    >>> assert len(events.reasons) == len(tracks.ids)
    """

    snapshots: tuple[int, ...]
    ids: tuple[int, ...]
    id_field: str
    refs: tuple[SavedResultRef | None, ...]
    frame_reasons: tuple[str | None, ...]
    times_gyr: np.ndarray
    radius_kpc: np.ndarray
    centers_kpc: np.ndarray
    boxsize_kpc: np.ndarray
    coverage_kpc: np.ndarray
    velocity_frame: str | None
    center_velocities_kms: np.ndarray | None
    hubble_kms_mpc: np.ndarray | None
    max_snapshot_gap: int | None
    max_step_gyr: float | None
    min_excursion: float
    max_pericentre_cos: float | None
    pericentre_span: SimArray
    apocentre_span: SimArray
    entry_bracket: np.ndarray
    pericentre_bracket: np.ndarray
    apocentre_bracket: np.ndarray
    pericentre_time: SimArray
    apocentre_time: SimArray
    pericentre_radius: SimArray
    apocentre_radius: SimArray
    pericentre_sampled: np.ndarray
    apocentre_sampled: np.ndarray
    pericentre_cos: np.ndarray
    direction: np.ndarray
    phase: np.ndarray
    reasons: np.ndarray
    warnings: tuple[str, ...]

    def _unique(self) -> np.ndarray:
        """Use each particle once even if the query requested it repeatedly."""
        if "repeated_ids" not in self.warnings:
            return np.arange(len(self.ids))
        first = np.unique(_id_array(self.ids, "ids"), return_index=True)[1]
        return np.sort(first)  # Preserve input order for masks, weights and seeded resampling.

    def masks(self, snapshot: int, *, ids: ArrayLike | None = None) -> dict[str, np.ndarray]:
        """Return disjoint particle masks in query order or a supplied ID order.

        Parameters
        ----------
        snapshot : int
            Output number on the recorded axis.
        ids : array-like of int, optional
            IDs of a target selection in the same namespace.

        Returns
        -------
        dict
            Boolean arrays named first_infall, orbiting, unknown and missing.
            Untracked IDs are unknown. A queried but absent sample is missing.

        Notes
        -----
        Classification is retrospective. A later sample may confirm a previous
        turn. Apply masks to a snapshot only after aligning its IDs.

        Examples
        --------
        >>> masks = events.masks(events.snapshots[-1], ids=sim.dm["iord"])
        >>> orbiting = sim.dm[masks["orbiting"]]
        >>> assert len(orbiting) == masks["orbiting"].sum()
        """
        code = self.phase[self.snapshots.index(as_integer(snapshot, "snapshot", 0))]
        if ids is not None:
            unique = self._unique()
            source, target = match_ids(tuple(self.ids[i] for i in unique), ids)
            aligned = np.zeros(len(_id_array(ids, "ids")), dtype=code.dtype)
            aligned[target] = code[unique[source]]
            code = aligned
        return {name: code == i for i, name in enumerate(PHASES)}


# Subtracting two absolute ages can lose several digits of a short interval.
_CLOCK_RTOL = 4 * np.finfo(float).eps


def _lengths(tracks: ParticleTrajectories, values: float | Mapping[int, float], name: str) -> np.ndarray:
    if isinstance(values, Mapping):
        lengths = _coordinates(tracks.snapshots, tracks.reasons, values, "kpc", name)
    else:
        lengths = np.full(len(tracks.snapshots), _number(values, "kpc", name))
    if np.any(lengths <= 0):
        raise ValueError(f"{name} must be positive.")
    return lengths


def _vectors(tracks: ParticleTrajectories, centers: Mapping[int, ArrayLike] | None, unit: str, name: str) -> np.ndarray:
    xyz = np.zeros((len(tracks.snapshots), 3))
    if centers is not None:
        if not isinstance(centers, Mapping):
            raise ValueError(f"{name} must map outputs to physical vectors.")
        for i, snap in enumerate(tracks.snapshots):
            if tracks.reasons[i] is not None and snap not in centers:
                xyz[i] = np.nan
                continue
            if snap not in centers:
                raise ValueError(f"{name} missing for snapshot {snap}.")
            center = _array(centers[snap], name, unit)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError(f"{name} requires finite three-vectors.")
            xyz[i] = center
    return xyz


def _coverage(
    tracks: ParticleTrajectories,
    aperture: np.ndarray,
    boxsize_kpc: float | Mapping[int, float] | None,
    coverage_kpc: float | Mapping[int, float] | None,
    warnings: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Validate the declared extent and the physical periodic box independently."""
    n = len(tracks.snapshots)
    boxes = np.full(n, np.nan)
    coverage = np.full(n, np.inf)
    if boxsize_kpc is not None:
        boxes = _lengths(tracks, boxsize_kpc, "boxsize_kpc")
        if np.any(2 * aperture >= boxes):
            raise ValueError("Entry radii must be smaller than half the periodic boxsize_kpc.")
    if coverage_kpc is None:
        warnings.append("coverage_unverified")
    else:
        coverage = _lengths(tracks, coverage_kpc, "coverage_kpc")
        if np.any(coverage <= aperture):
            warnings.append("limited_aperture")
    return boxes, coverage


def _usable_radius(coverage: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Keep equality at the survey limit but exclude the half-box in these units."""
    return np.where(np.isfinite(periods), np.minimum(coverage, np.nextafter(periods / 2, 0)), coverage)


def _velocity_frame(
    tracks: ParticleTrajectories,
    frame: str | None,
    velocities: Mapping[int, ArrayLike] | None,
    hubble: float | Mapping[int, float] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return centre velocities in km/s and the expansion rate in km/s/Mpc."""
    if frame not in (None, "proper", "peculiar"):
        raise ValueError("velocity_frame must be proper, peculiar or None.")
    if (frame == "peculiar") != (hubble is not None):
        raise ValueError("Supply hubble_kms_mpc exactly for peculiar velocities.")
    if frame is None:
        if velocities is not None:
            raise ValueError("center_velocities_kms requires an explicit velocity_frame.")
        return None
    if tracks.velocity is None:
        raise ValueError("A velocity frame requires measured particle velocities.")
    if tracks.velocity.shape != tracks.position.shape:
        raise ValueError("Velocity measurements must match the position shape.")
    center = _vectors(tracks, velocities, "km s^-1", "center_velocities_kms")
    unit = "km s^-1 Mpc^-1"
    if isinstance(hubble, Mapping):
        rate = _coordinates(tracks.snapshots, tracks.reasons, hubble, unit, "hubble_kms_mpc")
    else:
        constant = 0.0 if hubble is None else _number(hubble, unit, "hubble_kms_mpc")
        rate = np.full(len(tracks.snapshots), constant)
    return center, rate


def _velocities(
    tracks: ParticleTrajectories,
    part: slice,
    xyz: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray] | None,
    scale: float,
) -> np.ndarray | None:
    if frame is None:
        return None
    center, rate = frame
    assert tracks.velocity is not None  # Validated when the velocity frame was selected.
    factor = tracks.velocity.units.ratio("km s^-1")
    relative = np.asarray(tracks.velocity[:, part], dtype=float) * factor - center[:, None]
    relative *= units.Unit("km s^-1").ratio("kpc Gyr^-1") * scale
    relative += (rate * units.Unit("km s^-1 Mpc^-1").ratio("Gyr^-1"))[:, None, None] * xyz
    if not np.isfinite(relative[tracks.present[:, part]]).all():
        raise ValueError("Observed physical velocities must be finite.")
    return relative


def _columns(n: int, size: int) -> dict[str, np.ndarray]:
    columns = {
        "reasons": np.empty(size, dtype=object),
        "direction": np.full((size, 3), np.nan),
        "phase": np.zeros((n, size), dtype=np.uint8),
        "pericentre_cos": np.full(size, np.nan),
        "entry_bracket": np.full((size, 2), -1, dtype=np.int64),
    }
    for name in ("pericentre", "apocentre"):
        columns[name + "_time"] = np.full(size, np.nan)
        columns[name + "_radius"] = np.full(size, np.nan)
        columns[name + "_span"] = np.full(size, np.nan)
        columns[name + "_sampled"] = np.zeros(size, dtype=bool)
        columns[name + "_bracket"] = np.full((size, 2), -1, dtype=np.int64)
    return columns


def splashback_events(
    tracks: ParticleTrajectories,
    radius_kpc: float | Mapping[int, float],
    *,
    times_gyr: Mapping[int, float],
    centers_kpc: Mapping[int, ArrayLike] | None = None,
    boxsize_kpc: float | Mapping[int, float] | None = None,
    coverage_kpc: float | Mapping[int, float] | None = None,
    velocity_frame: str | None = None,
    center_velocities_kms: Mapping[int, ArrayLike] | None = None,
    hubble_kms_mpc: float | Mapping[int, float] | None = None,
    max_snapshot_gap: int | None = 1,
    max_step_gyr: float | None = None,
    min_excursion: float = 0.02,
    max_pericentre_cos: float | None = 0.5,
) -> SplashbackEvents:
    """Identify first pericentres, first apocentres and infall states on particle tracks.

    Use a continuous particle sample spanning both sides of entry, extending
    beyond the expected apocentres. The positions and centres must share
    physical axes, with the same orientation across time. The measurement
    uses changes in physical separation by default. Velocities are opt-in.

    Parameters
    ----------
    tracks : ParticleTrajectories
        Detached physical positions from a sample mapping or a branch study.
    radius_kpc : float or mapping
        Positive entry radius, usually R200m in kpc, fixed or keyed by output.
    times_gyr : mapping
        Snapshot numbers to strictly increasing physical ages in Gyr.
    centers_kpc : mapping, optional
        Halo centre per output in physical kpc. Omit for centred tracks.
    boxsize_kpc : float or mapping, optional
        Physical cubic period by output or constant. Omit for isolated data.
    coverage_kpc : float or mapping, optional
        Maximum usable physical radius by output or constant. Interpolate
        the effective limit linearly at apocentre. A missing particle
        still breaks the track within this radius.
    velocity_frame : {"proper", "peculiar"} or None
        Enable velocity-confirmed turns. Proper velocities include expansion.
        Omit for a reconstruction from physical positions alone.
    center_velocities_kms : mapping, optional
        Centre velocity in the same convention per epoch, in km/s. Omit for
        velocities already in the halo rest frame.
    hubble_kms_mpc : float or mapping, optional
        Expansion rate H in km/s/Mpc, required only for peculiar velocities.
    max_snapshot_gap : int or None, default 1
        Largest allowed output-number increment, None to disable this check.
    max_step_gyr : float, optional
        Longest allowed interval between samples. Set from the shortest
        orbital timescale of interest. Omission records a cadence warning.
    min_excursion : float, default 0.02
        Minimum radial change on each leg in units of the entry aperture.
    max_pericentre_cos : float or None, default 0.5
        Upper limit on the minimum cosine to the pre-entry direction from
        just before the turn to two samples after it. None disables the test.

    Returns
    -------
    SplashbackEvents
        Brackets, physical times and radii, apocentre directions, particle
        phases, saved references and explicit censoring diagnostics.

    See Also
    --------
    particle_trajectories : Align particle samples from a branch or mapping.
    first_infall : Bracket aperture crossings independently of radial motion.
    splashback_radius : Summarize resolved events near a chosen epoch.

    Notes
    -----
    Entry requires r < R and inward motion. Require two decreasing and two
    increasing intervals around pericentre and the reverse at apocentre.
    A single tied pair uses its midpoint. Otherwise fit a local quadratic
    in physical time, keeping the sampled extremum if the vertex is invalid.
    With velocities, require consistent sign changes and instead use cubic
    Hermite interpolation of r squared with derivative 2 r dot v. Peculiar
    velocities receive H times the minimum-image physical displacement.
    Check the full leg for earlier sign reversals. A resolved exterior
    reversal with angular progress before entry yields prior_reversal,
    leaving subsequent phases unknown. An interruption or ambiguous reversal
    cannot be skipped in a first orbit. An entry-selected population misses
    some wide orbits. Infall labels require a continuous observed approach
    from outside and, if requested, negative radial velocity.

    References
    ----------
    Diemer (2017), ApJS 231, 5, section 4. Diemer (2022), MNRAS 513, 573,
    section 2.4.

    Examples
    --------
    Use a preloaded detached branch study with particle column dm and a
    mapping ages of its cosmic times in Gyr.

    >>> from pynbodyext.properties import particle_trajectories, splashback_events
    >>> tracks = particle_trajectories(study, "dm")
    >>> events = splashback_events(tracks, 200, times_gyr=ages)
    >>> assert events.phase.shape == tracks.present.shape
    """
    snaps = tracks.snapshots
    n, size = len(snaps), len(tracks.ids)
    if not n or tracks.present.shape != (n, size) or tracks.position.shape != (n, size, 3):
        raise ValueError("Expected aligned particle tracks and at least one snapshot.")
    axis = _axis(snaps, tracks.reasons, tracks.refs, times_gyr, max_snapshot_gap)
    breaks = list(axis.reasons)
    warnings = []
    if max_step_gyr is None:
        warnings.append("cadence_unverified")
    else:
        max_step_gyr = _number(max_step_gyr, "Gyr", "max_step_gyr")
        if max_step_gyr <= 0:
            raise ValueError("max_step_gyr must be positive.")
        limit = max_step_gyr + _CLOCK_RTOL * axis.times[1:]
        for i in np.flatnonzero(np.diff(axis.times) > limit) + 1:
            breaks[i] = breaks[i] or "time_gap"
    min_excursion = _number(min_excursion, "1", "min_excursion")
    if not 0 <= min_excursion < 1:
        raise ValueError("min_excursion must be in [0, 1).")
    if max_pericentre_cos is not None:
        max_pericentre_cos = _number(max_pericentre_cos, "1", "max_pericentre_cos")
        if not -1 <= max_pericentre_cos <= 1:
            raise ValueError("max_pericentre_cos must be in [-1, 1].")
    aperture = _lengths(tracks, radius_kpc, "radius_kpc")
    centers = _vectors(tracks, centers_kpc, "kpc", "centers_kpc")
    velocity = _velocity_frame(tracks, velocity_frame, center_velocities_kms, hubble_kms_mpc)
    boxes, coverage = _coverage(tracks, aperture, boxsize_kpc, coverage_kpc, warnings)
    if len(set(tracks.ids)) < size:
        warnings.append("repeated_ids")

    columns = _columns(n, size)
    # Keep thresholds in position units until after the comparisons. Avoid
    # rounding a point on a converted aperture into the halo.
    scale = units.kpc.ratio(tracks.position.units)
    # A unit conversion can round a strict upper limit back onto the
    # half-period, where two images are equally near.
    periods = boxes * scale
    limits = _usable_radius(coverage * scale, periods)
    block = max(1, 500_000 // n)
    for start in range(0, size, block):
        part = slice(start, start + block)
        xyz = np.asarray(tracks.position[:, part], dtype=float) - centers[:, None] * scale
        for i in np.flatnonzero(np.isfinite(boxes)):
            xyz[i] = minimum_image(xyz[i], periods[i])
        passages(
            xyz,
            _velocities(tracks, part, xyz, velocity, scale),
            tracks.present[:, part],
            axis.times,
            np.asarray(snaps),
            np.asarray(breaks, dtype=object),
            aperture * scale,
            limits,
            min_excursion,
            max_pericentre_cos,
            {k: v[:, part] if k == "phase" else v[part] for k, v in columns.items()},
        )
    for name in ("pericentre", "apocentre"):
        columns[name + "_time"] = SimArray(columns[name + "_time"], "Gyr")
        for key in ("_radius", "_span"):
            columns[name + key] = SimArray(columns[name + key] / scale, "kpc")
    reasons = columns["reasons"]
    if np.any(reasons == "left_censored"):
        warnings.append("left_censored")
    if np.any((reasons == "particle_missing") | (reasons == "outside_coverage")):
        warnings.append("interrupted_tracks")
    return SplashbackEvents(
        snapshots=snaps,
        ids=tracks.ids,
        id_field=tracks.id_field,
        refs=tracks.refs,
        frame_reasons=tuple(breaks),
        times_gyr=axis.times,
        radius_kpc=aperture,
        centers_kpc=centers,
        velocity_frame=velocity_frame,
        center_velocities_kms=velocity[0] if velocity is not None else None,
        hubble_kms_mpc=velocity[1] if velocity is not None and velocity_frame == "peculiar" else None,
        max_snapshot_gap=max_snapshot_gap,
        max_step_gyr=max_step_gyr,
        min_excursion=min_excursion,
        max_pericentre_cos=max_pericentre_cos,
        boxsize_kpc=boxes,
        coverage_kpc=_usable_radius(coverage, boxes),
        warnings=tuple(warnings),
        **columns,
    )
