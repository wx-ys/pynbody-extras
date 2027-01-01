"""Reference-controlled stellar migration from measured epochs or sampled particle tracks."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.actions import action_options
from pynbodyext.analysis.histories import migration_frames as frames
from pynbodyext.analysis.histories.birth_positions import birth_positions
from pynbodyext.analysis.histories.migration_budget import MigrationInterval, MigrationMatrix, compare, radial_axis
from pynbodyext.analysis.histories.stellar_timeline import check_birth_history, stellar_clock
from pynbodyext.analysis.histories.timeline import timeline_values
from pynbodyext.analysis.histories.trajectories import ParticleTrajectories
from pynbodyext.analysis.orbital_frame import basis
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.stellar_features import formation_coordinates
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.calculate.study.table import SavedResultRef, StudyTable
from pynbodyext.kernels.catalogue import column_values
from pynbodyext.kernels.circularity import radial_grid
from pynbodyext.kernels.intervals import SampleAxis
from pynbodyext.kernels.orbit_units import MOMENTUM, physical
from pynbodyext.util._integers import is_integer
from pynbodyext.util.arrays import increasing_edges, integer_ids, match_ids, scalar_in_units

__all__ = ["RadialMigration", "MigrationInterval", "MigrationMatrix", "radial_migration"]


class RadialMigration(Measurement):
    """Detached stellar epochs measured with a common field and each epoch's own field.

    Attributes
    ----------
    snapshots, times, reasons, refs : sequences
        Sorted snapshot numbers, Gyr clocks, explicit gaps and original result receipts.
    epochs : tuple
        Per-epoch IDs, masses, birth clocks, chart, models, quality codes
        and three sets of measurements. Missing observations are None.
    reference, reference_axis : PotentialModel, ndarray
        Fixed model in its aligned coordinates and its pole in common axes.
        A changed z direction or projection removes native fit metadata from
        the aligned model. Inspect each epoch's measurements for the original
        decision, sample coverage and source_to_aligned rotation.
    intervals : tuple
        Adjacent comparisons, with None across a gap. Derived on access from
        measured arrays without rereading particles or re-evaluating fields.

    See Also
    --------
    radial_migration : Measure a history in the three references.
    MigrationInterval : Query a pair of measured endpoints.

    Notes
    -----
    The common chart still follows the adopted centre and rest velocity.
    Centre errors remain in all three measurements. A changing pole can
    mimic angular momentum exchange. A changing reference can move the
    circular radius at unchanged angular momentum.

    Examples
    --------
    Given a measured history h,

    >>> assert len(h.intervals) + 1 == len(h.snapshots)
    """

    if TYPE_CHECKING:
        snapshots: tuple[int, ...]
        epochs: tuple[Measurement | None, ...]
        times: SimArray
        reasons: tuple[str | None, ...]
        reference: PotentialModel

    @property
    def refs(self) -> tuple[SavedResultRef | None, ...]:
        """Restore the pinned receipts for the measured entries, including explicit gaps."""
        return tuple(SavedResultRef.from_dict(r) if r is not None else None for r in self["receipts"])

    @property
    def intervals(self) -> tuple[MigrationInterval | None, ...]:
        """Return adjacent comparisons without bridging missing samples or long cadence gaps."""
        return tuple(
            None
            if self.epochs[i] is None or self.epochs[i + 1] is None or self.reasons[i + 1] is not None
            else self.compare(s, self.snapshots[i + 1])
            for i, s in enumerate(self.snapshots[:-1])
        )

    def _index(self, snapshot: int) -> int:
        if not is_integer(snapshot, 0) or snapshot not in self.snapshots:
            raise ValueError("Choose a measured snapshot in this history.")
        index = self.snapshots.index(snapshot)
        if self.epochs[index] is None:
            raise ValueError("Cannot use a missing snapshot as an endpoint.")
        return index

    def compare(self, start: int, stop: int, *, allow_gaps: bool = False) -> MigrationInterval:
        """Compare two measured snapshots on the same history.

        Parameters
        ----------
        start, stop : int
            Increasing snapshot numbers in the history.
        allow_gaps : bool, default False
            Permit an endpoint-only comparison across an explicit break.
            Such comparisons retain gap=True and no continuous rows.

        Returns
        -------
        MigrationInterval
            Exact-ID match and two-sided mass and angular momentum budgets.
        """
        a, b = self._index(start), self._index(stop)
        if a >= b or not isinstance(allow_gaps, bool):
            raise ValueError("Use increasing endpoints and a Boolean allow_gaps.")
        gap = any(x is not None for x in self.reasons[a + 1 : b + 1])
        if gap and not allow_gaps:
            raise ValueError("A gap separates these epochs. Set allow_gaps=True for endpoints only.")
        first, last = self.epochs[a], self.epochs[b]
        assert first is not None and last is not None
        return compare(first, last, self.epochs[a + 1 : b], gap, self["edges"], self["max_axis_tilt"])

    def _epoch(self, at: int | None) -> Measurement:
        if at is None:
            at = next(s for s, f in zip(reversed(self.snapshots), reversed(self.epochs), strict=True) if f is not None)
        sample = self.epochs[self._index(at)]
        assert sample is not None
        return sample

    def birth_radii(
        self,
        ids: Any,
        position: Any,
        *,
        space: str,
        at: int | None = None,
        interpolation: str = "linear",
        times_gyr: Any = None,
        box_size: Any = None,
        max_interval: Any = None,
    ) -> Measurement:
        """Project recorded birth positions in the frame interpolated to each star's formation.

        Parameters
        ----------
        ids, position : array-like
            Unique birth catalogue IDs and absolute (N,3) positions in
            the common unrotated chart, with the same origin as the centres.
        space : {"physical", "comoving"}
            For stored times supply physical kpc. For stored scale factors
            supply comoving kpc without any Hubble scaling. The returned
            radius always uses physical kpc at formation.
        at : int, optional
            Snapshot defining the target stars and their formation dates,
            by default the last measured one.
        interpolation : {"linear", "hermite"}
            Interpolate centres linearly or with cubic Hermite curves using
            bulk velocities. The latter must be the centre derivatives
            in physical space or peculiar velocities in comoving space.
        times_gyr : array-like, optional
            For scale factors, give cosmic formation times aligned with
            the catalogue to interpolate in time. Required for Hermite.
            Otherwise linear interpolation uses the stored birth clock.
        box_size : length, optional
            Period of the common cubic chart in the supplied space.
        max_interval : time, optional
            Refuse longer time brackets. Bare values are Gyr.

        Returns
        -------
        Measurement
            IDs, radius, status and lower and upper timeline indices.
            Duration in Gyr records the interpolation baseline. The
            physical centre correction relative to the linear chord is
            reported in kpc. Pass ids and radius to cohorts.

        Notes
        -----
        The pole is a normalized linear interpolation. No interpolation
        bridges an explicit gap, missing pole or rejected tilt. An exact
        snapshot uses that snapshot alone. Test centre sampling against
        intermediate frames. A birth relative to the main system need not
        be a birth in its disk.
        """
        return birth_positions(
            self.epochs,
            self.reasons,
            self._epoch(at),
            ids,
            position,
            space=space,
            interpolation=interpolation,
            times_gyr=times_gyr,
            box_size=box_size,
            max_interval=max_interval,
            max_tilt=self["max_axis_tilt"],
        )

    def cohorts(
        self, by: str, edges: Any, *, at: int | None = None, ids: Any = None, values: Any = None
    ) -> Measurement:
        """Freeze ID groups using one measured epoch or an independently keyed catalogue.

        Parameters
        ----------
        by : {"age", "metallicity", "birth_radius", "custom"}
            Age in Gyr, a specified dimensionless abundance, actual birth
            radius in kpc or a dimensionless numeric property.
        edges : array-like
            Increasing group boundaries. The last upper endpoint is included.
        at : int, optional
            Snapshot defining membership, by default the last measured one.
        ids, values : array-like, optional
            Exact unique IDs and one value per ID. Supply both except for
            ages computed from recorded physical formation times. Convert
            scale factors to ages with the intended cosmology before use.

        Returns
        -------
        Measurement
            A tuple of groups to pass as ids to matrix, budget or exchange.
            Missing values and valid out-of-range stars have separate keys.

        Notes
        -----
        Age means age at the selected epoch. Birth radius requires an
        independent measurement in a stated birth chart. The first observed
        radius is never substituted.
        """
        units = {"age": "Gyr", "metallicity": "1", "birth_radius": "kpc", "custom": "1"}
        if by not in units:
            raise ValueError(f"Choose a cohort coordinate in {tuple(units)}.")
        sample = self._epoch(at)
        at = sample["snapshot"]
        keys = sample["ids"]
        unit = units[by]
        axis = SampleAxis(physical(edges, unit, "edges"))
        if values is None and ids is None and by == "age":
            if sample["formation"] is None or sample["formation_kind"] != "time":
                raise ValueError("Ages need physical formation times or a supplied ID and age catalogue.")
            data = np.maximum(0, sample["time_gyr"] - formation_coordinates(sample))
        else:
            if ids is None or values is None:
                raise ValueError("Supply both ids and values for the requested cohorts.")
            catalogue = integer_ids(ids, "cohort catalogue", unique=True)
            quantity = column_values(values, by, unit)
            if len(quantity) != len(catalogue):
                raise ValueError("Use one value per cohort ID.")
            i, j = match_ids(keys, ids)
            data = np.full(len(keys), np.nan)
            data[i] = quantity[j]
        if by in ("age", "birth_radius") and np.any(data < 0):
            raise ValueError("Ages and birth radii must be nonnegative.")
        index, valid = axis.assign(data)
        return Measurement(
            at=at,
            by=by,
            edges=SimArray(axis.edges.copy(), unit),
            groups=tuple(keys[index == i] for i in range(axis.nbins)),
            missing_ids=keys[~np.isfinite(data)],
            outside_ids=keys[np.isfinite(data) & ~valid],
        )


def _reference(
    samples: dict[int, Measurement], reference: int | PotentialModel | None, axis: Any, average: bool
) -> tuple[frames.ReferenceField, np.ndarray, int | None]:
    if isinstance(reference, PotentialModel):
        pole = basis((0, 0, 1) if axis is None else axis)
        return frames.aligned_model(reference, pole[2], average, pole), pole, None
    if axis is not None:
        raise ValueError("reference_axis applies only to an explicit reference potential.")
    if reference is None:
        reference = min(samples)
    if not is_integer(reference, 0) or reference not in samples:
        raise ValueError("Choose a measured reference snapshot.")
    selected = samples[int(reference)]
    if not np.isfinite(selected["axis"]).all():
        raise ValueError("The reference snapshot has no directed pole. Choose a different reference.")
    common = basis(selected["axis"])
    rotation = common @ selected["orientation"]
    fixed = frames.aligned_model(selected["model"], selected["local_axis"], average, rotation)
    return fixed, common, int(reference)


def _inputs(
    source: Any,
    label: str | None,
    track_frames: Any,
    orientations: Any,
    times: Mapping[int, float],
    scales: Mapping[int, float] | None,
    max_gap: int | None,
) -> tuple[dict[int, Measurement], Any, np.ndarray | None]:
    tracked = isinstance(source, ParticleTrajectories)
    if tracked:
        if label is not None:
            raise ValueError("Do not specify a Study column for trajectories.")
        measured, gaps, refs = frames.track_samples(source, track_frames)
    else:
        if track_frames is not None:
            raise ValueError("Use track_frames only with ParticleTrajectories.")
        measured, gaps, refs = timeline_values(source, label)
    clock, scale = stellar_clock(measured, gaps, refs, times, scales, max_gap)
    if orientations is not None and (
        not isinstance(orientations, Mapping) or not measured.keys() <= orientations.keys()
    ):
        raise ValueError("Supply orientations for every measured epoch.")
    samples: dict[int, Measurement] = {}
    for i, s in enumerate(clock.snapshots):
        if s not in measured:
            continue
        rotation = np.eye(3) if orientations is None else frames.orientation(orientations[s])
        sample = frames.prepare(measured[s], s, clock.times[i], None if scale is None else scale[i], rotation, tracked)
        samples[s] = sample
    check_birth_history(tuple(samples.values()))
    return samples, clock, scale


def _grid(samples: dict[int, Measurement], radii: Any) -> np.ndarray:
    if radii is not None:
        grid = increasing_edges(physical(radii, "kpc", "radii"), "radii").copy()
        if len(grid) < 2 or grid[0] <= 0:
            raise ValueError("Use at least two positive curve radii.")
        return grid
    lengths = np.concatenate([np.linalg.norm(s["p"], axis=1) for s in samples.values()])
    return radial_grid(lengths, (np.inf, -np.inf, np.inf), np.array([0.0, 0.0, 1.0]))


def radial_migration(
    source: StudyTable | Mapping[int, Any] | ParticleTrajectories,
    label: str | None = None,
    *,
    times_gyr: Mapping[int, float],
    edges: Any,
    scale_factors: Mapping[int, float] | None = None,
    reference: int | PotentialModel | None = None,
    reference_axis: Any = None,
    orientations: Mapping[int, Any] | None = None,
    track_frames: Mapping[int, Mapping[str, Any]] | None = None,
    symmetrize: bool = False,
    method: str = "auto",
    focal_length: Any = None,
    order: int = 64,
    rtol: float = 1e-6,
    gamma: float = 0.0,
    max_defect: float = 0.1,
    radii: Any = None,
    min_lz: Any = 0.0,
    max_axis_tilt: Any = 30.0,
    max_snapshot_gap: int | None = None,
) -> RadialMigration:
    """Measure radial migration and action changes with controlled pole and field choices.

    Parameters
    ----------
    source : mapping, StudyTable or ParticleTrajectories
        StellarFeatures or StellarComponents by snapshot with explicit None
        gaps, a recorded branch, or tracks of stars with velocities and mass.
    label : str, optional
        Required measured column of a branch study.
    times_gyr : mapping
        Strictly increasing cosmic times in Gyr keyed by snapshot.
    edges : array-like
        Nonnegative physical radius boundaries in kpc for migration matrices.
    scale_factors : mapping, optional
        Required for scale-factor formation dates. Keys follow times_gyr.
    reference : int or PotentialModel, optional
        Snapshot anchoring the fixed pole and field, default first measured.
        Alternatively supply a centred external model in the common axes.
    reference_axis : array-like, optional
        Directed pole of the external model, default positive z.
    orientations : mapping, optional
        Proper rotations from each input chart to common inertial axes.
        Omit only for a common orientation. Centres and velocities remain local.
    track_frames : mapping, optional
        For tracks, one mapping per measured epoch with potential, axis,
        center, bulk_velocity and optional box_size. Use mass and optionally
        formation (Gyr) or aform in the sampled fields. If sampling
        promoted original float32 dates, set formation_single_unit in
        the frame to their original time unit or "1" for aform.
    symmetrize : bool, default False
        Explicitly project fields onto their even zonal parts.
    method, focal_length, order, rtol, gamma, max_defect : optional
        Shared orbital_actions settings. A constant focal length is in kpc.
    radii : array-like, optional
        Positive curve radii in kpc common to every reference.
    min_lz : angular momentum, default 0
        Lower bound for absolute guiding momentum in kpc km/s.
    max_axis_tilt : angle, default 30
        Largest permitted angle in degrees between local directed poles.
        The fixed-axis comparison survives a failed tilt test.
    max_snapshot_gap : int, optional
        Mark larger differences of snapshot number as cadence gaps.

    Returns
    -------
    RadialMigration
        Portable measured epochs with exact cohort queries and interval budgets.

    See Also
    --------
    StellarKinematics : Measure phase points relative to the galaxy.
    guiding_centre : Invert the circular angular momentum relation.
    orbital_actions : Review convergence, coordinate and reference limits.

    Notes
    -----
    Compare only the same integer ID namespace. At each end measure
    (fixed field, fixed pole), (fixed field, local pole), and (local
    field, local pole). These diagnostics separate reference choices
    under a stated ordering. They cannot identify irreversible heating
    or establish which perturbation changed an orbit.

    References
    ----------
    Sellwood & Binney (2002), MNRAS 336, 785.
    Halle et al. (2015), A&A 578, A58.

    Examples
    --------
    Given two measured stellar samples early and late with spherical models,

    >>> from pynbodyext.properties import radial_migration
    >>> h = radial_migration({8: early, 9: late}, times_gyr={8: 5, 9: 5.2}, edges=[0, 4, 8, 20])
    >>> assert h.intervals[0].matrix().count.shape == (3, 3)
    """
    focal, order, rtol, gamma, max_defect = action_options(
        method, focal_length, order, rtol, gamma, max_defect, symmetrize
    )
    options = {
        "method": method,
        "focal_length": focal,
        "order": order,
        "rtol": rtol,
        "gamma": gamma,
        "max_defect": max_defect,
    }
    tilt = scalar_in_units(max_axis_tilt, "deg", "max_axis_tilt")
    floor = scalar_in_units(min_lz, MOMENTUM, "min_lz")
    if not 0 <= tilt <= 90 or floor < 0:
        raise ValueError("Use max_axis_tilt between 0 and 90 degrees and nonnegative min_lz.")
    bins = radial_axis(edges)
    samples, clock, scales = _inputs(
        source, label, track_frames, orientations, times_gyr, scale_factors, max_snapshot_gap
    )
    fixed, common, anchor = _reference(samples, reference, reference_axis, symmetrize)
    grid = _grid(samples, radii)
    epochs = tuple(
        frames.measure_frame(samples[s], fixed, common, grid, symmetrize, floor, options, s == anchor)
        if s in samples
        else None
        for s in clock.snapshots
    )
    return RadialMigration(
        snapshots=clock.snapshots,
        times=SimArray(clock.times, "Gyr"),
        scale_factors=scales,
        reasons=clock.reasons,
        receipts=tuple(r.as_dict() if r is not None else None for r in clock.refs),
        epochs=epochs,
        reference=fixed.aligned,
        reference_axis=common[2],
        anchor=anchor,
        id_field=next(iter(samples.values()))["id_field"],
        edges=SimArray(bins.edges.copy(), "kpc"),
        radii=SimArray(grid, "kpc"),
        max_axis_tilt=tilt,
        min_lz=SimArray(floor, MOMENTUM),
        symmetrized=symmetrize,
        options=options,
        max_snapshot_gap=max_snapshot_gap,
    )
