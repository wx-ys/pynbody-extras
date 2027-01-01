"""Excess-mass histories for tracked collisionless populations on a detached timeline."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.analysis.histories.trajectories import ParticleTrajectories, particle_trajectories, validate_tracks
from pynbodyext.analysis.phase_space import phase_space_density
from pynbodyext.analysis.stellar_features import formation_cut, formation_values
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels import _phase_space as ps
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import match_ids, scalar_in_units

__all__ = ["MixingHistory", "PhaseSpaceMixing"]


@dataclass(frozen=True, slots=True, eq=False)
class MixingHistory:
    """Excess-mass curves with membership and resolution diagnostics by epoch.

    Attributes
    ----------
    snapshots, ids, id_field : tuple, tuple, str
        Increasing output numbers, requested IDs after formation cuts and ID field.
    thresholds : SimArray
        Shared density grid (T,) in Msol kpc⁻³ (km/s)⁻³.
    present, used : ndarray
        Observed and selected masks (epochs, IDs) in query order.
    current_mass, tracer_mass, resolved_mass : SimArray
        Actual mass of used rows, weight used for smoothing and weight
        with resolved estimates at each epoch in Msol.
    excess_mass, fraction : SimArray, ndarray
        D(f₀) in Msol and D divided by tracer mass, shape (epochs, T).
        Unmeasurable epochs have NaN curves.
    max_volume_fraction : ndarray
        Largest individual share of occupied volume above each threshold,
        shape (epochs, T). NaN for empty tails and unmeasurable epochs.
    median_neff, median_volume : ndarray, SimArray
        Per-epoch median effective count and kernel volume in kpc³ (km/s)³.
    reasons, refs : tuple, tuple
        None on success or a gap or support reason, and the saved sample
        reference when available, for each epoch.
    membership, mass_reference : str, int or None
        Selection policy and optional output whose masses were held fixed.
    formation_field, formed : str or None, SimArray or None
        Optional field and (lower, upper] limits in its sampled units.
    k, metric, kernel, leaf_size : int, str or tuple
        Common boundary rank, metric specification, kernel and partition size.

    See Also
    --------
    PhaseSpaceMixing : Fit a sequence of particle populations.

    Notes
    -----
    Missing frames retain their original reasons. The additional reasons
    empty, insufficient and unresolved distinguish no selected particles,
    too few neighbours and incomplete density support.

    Examples
    --------
    Given a history named old with two available epochs and fixed mass,

    >>> import numpy as np
    >>> assert np.allclose(old.tracer_mass, old.tracer_mass[0])
    >>> change = old.excess_mass[-1] - old.excess_mass[0]
    >>> assert change.shape == old.thresholds.shape
    """

    snapshots: tuple[int, ...]
    ids: tuple[int, ...]
    id_field: str
    thresholds: SimArray
    present: np.ndarray
    used: np.ndarray
    current_mass: SimArray
    tracer_mass: SimArray
    resolved_mass: SimArray
    excess_mass: SimArray
    fraction: np.ndarray
    max_volume_fraction: np.ndarray
    median_neff: np.ndarray
    median_volume: SimArray
    reasons: tuple[str | None, ...]
    refs: tuple[SavedResultRef | None, ...]
    membership: str
    mass_reference: int | None
    formation_field: str | None
    formed: SimArray | None
    k: int
    metric: str | tuple[float, float]
    kernel: str
    leaf_size: int

    def change(self, before: int, after: int, *, normalized: bool = False) -> np.ndarray:
        """Subtract two observed curves at explicit snapshot numbers.

        Parameters
        ----------
        before, after : int
            Earlier and later output numbers, both measured successfully.
            A gap between the two endpoints is allowed.
        normalized : bool, default False
            Subtract the two fractions D/M instead of the masses D.

        Returns
        -------
        ndarray
            Later minus earlier on the shared thresholds. Absolute changes
            carry mass units. Positive values indicate an increase.
        """
        a, b = as_integer(before, "before", 0), as_integer(after, "after", 0)
        if a >= b:
            raise ValueError("before must precede after.")
        if not isinstance(normalized, bool):
            raise ValueError("normalized must be a Boolean.")
        for snap in (a, b):
            if snap not in self.snapshots:
                raise ValueError(f"Unknown snapshot {snap}.")
            reason = self.reasons[self.snapshots.index(snap)]
            if reason is not None:
                raise ValueError(f"Cannot compare snapshot {snap} ({reason}).")
        curves = self.fraction if normalized else self.excess_mass
        return curves[self.snapshots.index(b)] - curves[self.snapshots.index(a)]


class PhaseSpaceMixing:
    """Compare excess-mass curves of specified particle populations through time.

    Parameters
    ----------
    source : ParticleTrajectories, StudyTable or mapping
        Tracks with unique IDs, velocities and a mass field, a detached branch study or
        a snapshot mapping of ParticleSample results with None for gaps.
        Use a common ID namespace, population, frame convention and query
        order. Include IDs of future stars when following their formation.
    label : str, optional
        ParticleSample column of the StudyTable only.

    Returns
    -------
    PhaseSpaceMixing
        Reusable detached tracks. Call measure for each population.

    See Also
    --------
    ParticleSample : Gather exact IDs, masses and optional formation fields.
    particle_trajectories : Assemble ordered frames with reasons and receipts.
    PhaseSpaceDensity : Measure one snapshot without a history.

    Notes
    -----
    Fit each selected population in isolation. Use separate samples for
    stars and dark matter. Supply externally identified IDs for a tidal
    remnant or orbit population. High density alone cannot identify a
    trapped orbit. Comparing changing mass or membership describes evolution
    without establishing collisionless mixing.

    Examples
    --------
    Use two stellar snapshots early and late and a unique list of particle IDs.

    >>> from pynbodyext.properties import ParticleSample, PhaseSpaceMixing
    >>> sample = ParticleSample(ids, fields={"mass": "Msol"})
    >>> mix = PhaseSpaceMixing({1: sample(early), 2: sample(late)})
    >>> old = mix.measure([0, 0.1, 1], mass_reference=1)
    >>> assert old.excess_mass.shape == (2, 3)
    """

    def __init__(
        self, source: ParticleTrajectories | StudyTable | Mapping[int, dict[str, Any] | None], label: str | None = None
    ) -> None:
        if isinstance(source, ParticleTrajectories):
            if label is not None:
                raise ValueError("A column label applies only to a StudyTable.")
            self.tracks = source
        else:
            self.tracks = particle_trajectories(source, label)
        validate_tracks(self.tracks, unique=True, require_mass=True)

    def _cohort(self, ids: Any, formed: Any, field: str) -> tuple[np.ndarray, SimArray | None]:
        track = self.tracks
        if ids is None:
            rows = np.arange(len(track.ids))
        else:
            rows, query = match_ids(track.ids, ids)
            if len(query) != len(ids):
                raise ValueError("Every requested ID must be in the sample query.")
            if len(np.unique(rows)) != len(rows):
                raise ValueError("Cohort IDs must be unique.")
        if formed is None:
            return rows, None
        if field not in track.fields:
            raise ValueError(f"Sample the formation field {field!r} to use formed.")
        if not isinstance(formed, (tuple, list)) or len(formed) != 2:
            raise ValueError("formed must be a (lower, upper) pair.")
        column = track.fields[field]
        lo, hi = (scalar_in_units(v, column.units, "formed") for v in formed)
        if not 0 <= lo < hi:
            raise ValueError("formed requires 0 <= lower < upper.")
        present = track.present[:, rows]
        values = np.asarray(column)[:, rows]
        first = values[np.argmax(present, axis=0), np.arange(len(rows))]
        if np.any(present & ~np.isclose(values, first[None, :], rtol=1e-6, atol=0)):
            raise ValueError("The formation field must be constant for each observed ID.")
        physical_time = units.has_unit(column) and not column.units.is_dimensionless()
        if physical_time:
            # Compare time cuts in Gyr. Bare bounds use the column's unit.
            def in_gyr(value: Any) -> float:
                if isinstance(value, str) or units.is_unit(value):
                    return scalar_in_units(value, "Gyr", "formed")
                point = value if units.has_unit(value) else SimArray(value, column.units)
                return float(formation_values(point.reshape(1), field, "time", 1, {})[0][0])

            lo, hi = map(in_gyr, formed)
            bounds = SimArray([lo, hi], "Gyr").in_units(column.units)
        else:
            bounds = SimArray([lo, hi], column.units)
        inside = np.zeros_like(present)
        for i, mask in enumerate(present):
            if not np.any(mask):
                continue
            scale = track.single_scales[i].get(field) if track.single_scales else None
            points = SimArray(values[i, mask], column.units)
            dates, factor = formation_values(
                points, field, "time" if physical_time else "scale_factor", len(points), {}, single_scale=scale
            )
            inside[i, mask] = (dates > formation_cut(lo, factor)) & (dates <= formation_cut(hi, factor))
        selected = (present & inside).any(axis=0)
        if (present & ~inside & selected).any():
            raise ValueError("Formation records for a shared ID disagree across the requested window.")
        return rows[selected], bounds

    def measure(
        self,
        thresholds: Any,
        *,
        ids: Any = None,
        formed: tuple[Any, Any] | None = None,
        formation_field: str = "aform",
        membership: str = "common",
        mass_reference: int | None = None,
        k: int = 32,
        metric: str | tuple[Any, Any] = "adaptive",
        kernel: str = "epanechnikov",
        leaf_size: int = 256,
        batch_size: int = 4096,
        workers: int = 1,
    ) -> MixingHistory:
        """Refit a cohort at every observed epoch on common physical thresholds.

        Parameters
        ----------
        thresholds : array-like
            Increasing nonnegative densities in Msol kpc⁻³ (km/s)⁻³.
        ids : integer sequence, optional
            Unique subset of sampled IDs in the desired order. Defaults to all.
        formed : pair, optional
            Select the interval (lower, upper] in the sampled formation units.
            The lower bound is nonnegative. Unobserved IDs cannot be classified.
        formation_field : str, default "aform"
            Stable per-ID field for the formation cut, such as a scale factor.
        membership : {"common", "available"}, default "common"
            Use the intersection over observed frames or each frame's present rows.
        mass_reference : int, optional
            Freeze weights at this snapshot for both density and excess mass.
            Every used ID must be present there. Otherwise use current masses.
        k, metric, kernel, leaf_size, batch_size, workers : optional
            The same estimator settings as phase_space_density for all frames.

        Returns
        -------
        MixingHistory
            Curves, masks, masses, support diagnostics and sample receipts.
            A gap or unresolved population yields a NaN curve and a reason.
        """
        grid = ps.thresholds(thresholds).copy()
        k, metric, kernel, leaf_size, batch_size, workers = ps.settings(
            k, metric, kernel, leaf_size, batch_size, workers
        )
        if membership not in ("common", "available"):
            raise ValueError("membership must be common or available.")
        track = self.tracks
        if track.velocity is None:
            raise ValueError("Phase-space mixing requires measured particle velocities.")
        rows, window = self._cohort(ids, formed, formation_field)
        present = track.present[:, rows]
        used = present.copy()
        observed = np.array([reason is None for reason in track.reasons])
        if membership == "common":
            used &= present[observed].all(axis=0)
        reference = None
        if mass_reference is not None:
            mass_reference = as_integer(mass_reference, "mass_reference", 0)
            if mass_reference not in track.snapshots:
                raise ValueError("Unknown mass reference snapshot.")
            reference = track.snapshots.index(mass_reference)
            if not observed[reference] or (used.any(axis=0) & ~present[reference]).any():
                raise ValueError("All used IDs must be present at the mass reference epoch.")
        n = len(observed)
        current, tracer, resolved, neff, volume = np.full((5, n), np.nan)
        excess = np.full((n, len(grid)), np.nan)
        largest_share = np.full_like(excess, np.nan)
        reasons = list(track.reasons)
        for i in np.flatnonzero(observed):
            selected = rows[used[i]]
            weights = track.fields["mass"]
            actual = ps.masses(weights[i, selected], len(selected))
            m = actual if reference is None else ps.masses(weights[reference, selected], len(selected))
            current[i], tracer[i] = actual.sum(), m.sum()
            if len(selected) <= k:
                resolved[i] = 0
                reasons[i] = "insufficient" if len(selected) else "empty"
                continue
            data = phase_space_density(
                track.position[i, selected],
                track.velocity[i, selected],
                m,
                k=k,
                metric=metric,
                kernel=kernel,
                leaf_size=leaf_size,
                batch_size=batch_size,
                workers=workers,
            )
            resolved[i] = m[data.valid].sum()
            if not data.valid.all():
                reasons[i] = "unresolved"
                continue
            neff[i] = np.median(data.neff)
            volume[i] = np.median(np.asarray(data.support_volume))
            curve = data.distribution(grid)
            excess[i] = curve.excess_mass
            largest_share[i] = curve.max_volume_fraction
        return MixingHistory(
            snapshots=track.snapshots,
            ids=tuple(track.ids[j] for j in rows),
            id_field=track.id_field,
            thresholds=SimArray(grid, ps.DENSITY),
            present=present,
            used=used,
            current_mass=SimArray(current, "Msol"),
            tracer_mass=SimArray(tracer, "Msol"),
            resolved_mass=SimArray(resolved, "Msol"),
            excess_mass=SimArray(excess, "Msol"),
            fraction=excess / tracer[:, None],
            max_volume_fraction=largest_share,
            median_neff=neff,
            median_volume=SimArray(volume, ps.VOLUME),
            reasons=tuple(reasons),
            refs=track.refs,
            membership=membership,
            mass_reference=mass_reference,
            formation_field=formation_field if window is not None else None,
            formed=window,
            k=k,
            metric=metric,
            kernel=kernel,
            leaf_size=leaf_size,
        )
