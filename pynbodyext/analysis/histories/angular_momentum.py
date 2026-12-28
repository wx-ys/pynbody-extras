"""Interval angular momentum accounts from detached particle and surface measurements."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.torque import TORQUE
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels._orbit_units import FREQUENCY, KPC_PER_MYR, SPEED
from pynbodyext.util._integers import check_integer
from pynbodyext.util.arrays import integer_ids

from ._angular import MOMENTUM, Samples, changes, channels, series, surface_rates, times_myr
from ._kicks import Impulses

__all__ = ["AngularMomentumBudget", "angular_momentum_budget"]


class AngularMomentumBudget(Measurement):
    """Report angular momentum stocks, integrated terms and unassigned residuals.

    Attributes
    ----------
    snapshots, time, dt : array-like
        Ordered snapshot numbers, physical time and interval durations in Myr.
    angular_momentum, delta : SimArray
        Observed endpoint stocks (N, 3) and differences (N-1, 3) in
        Msol kpc km/s. Missing members are excluded from the observed stock.
    terms, quadrature, impulses : dict
        Applied interval contributions, sampled estimates and supplied impulses.
        Each vector array has shape (N-1, 3) and angular momentum units.
        Express vectors in the final basis of each interval.
    predicted, residual : SimArray
        Sum of applied terms and delta minus that sum. Undefined on invalid intervals.
    matched, entered, exited : ndarray
        Numbers of common members and observed changes of membership per interval.
    image_jumps, center_jumps : ndarray
        Count of matched levers and flag for an origin whose fractional
        displacement reaches half a box on any axis. Such intervals are invalid.
    mass_change, membership : SimArray
        Common-ID mass diagnostic and incoming minus outgoing angular momentum.
    valid, coverage, surface_coverage : array-like or dict
        Finite usable intervals, observed fraction of fixed IDs at each epoch and
        independent area fractions per surface field. Validity does not imply
        complete force data or a resolved time history.
    kick_coverage : dict
        Number of recorded and used kicks per interval and channel with
        optional completeness flags. Missing endpoint pairs have used = -1.

    See Also
    --------
    angular_momentum_budget : Construct a budget.

    Notes
    -----
    Unknown force channels have no assigned contribution. A finite residual can
    include sampling, changing membership, missing physics and force errors.

    Examples
    --------
    With a measured result named budget, inspect every included channel.

    >>> from pynbodyext.properties import AngularMomentumBudget
    >>> assert isinstance(budget, AngularMomentumBudget)
    >>> assert budget.residual.shape == (len(budget.time) - 1, 3)
    """

    def cumulative(self, *, start: int = 0) -> Measurement:
        """Sum the reported changes, contributions and residuals without bridging gaps.

        Parameters
        ----------
        start : int, default 0
            Index of the starting epoch. Use a later index to restart after a gap.

        Returns
        -------
        Measurement
            Cumulative terms, delta, predicted and residual in angular momentum
            units, ending times and a valid mask. The first invalid interval and
            all subsequent sums are undefined. When axes vary, sums describe
            changes in the reported components including the rotation term.
        """
        check_integer(start, "start", 0)
        if start >= len(self["valid"]):
            raise ValueError("start must leave at least one interval.")
        valid = np.logical_and.accumulate(self["valid"][start:])

        def total(values: SimArray) -> SimArray:
            sums = np.cumsum(np.asarray(values.in_units(MOMENTUM))[start:], axis=0)
            sums[~valid] = np.nan
            return _amount(sums)

        return Measurement(
            time=self["time"][start + 1 :].copy(),
            valid=valid,
            terms={name: total(value) for name, value in self["terms"].items()},
            delta=total(self["delta"]),
            predicted=total(self["predicted"]),
            residual=total(self["residual"]),
        )


def _cohort(samples: Samples, mode: str, ids: Any, volume: bool) -> np.ndarray | None:
    if mode == "eulerian":
        if ids is not None:
            raise ValueError("A fixed set of IDs requires lagrangian mode.")
        return None
    if mode != "lagrangian":
        raise ValueError("mode must be lagrangian or eulerian.")
    if volume:
        raise ValueError("Surface transport requires an eulerian budget.")
    fixed = samples.cohort if ids is None else integer_ids(ids, "ids", unique=True)
    if not len(fixed):
        raise ValueError("The fixed cohort must contain at least one ID.")
    return fixed


def _average(x: np.ndarray) -> np.ndarray:
    return 0.5 * (x[1:] + x[:-1])


def _amount(x: np.ndarray) -> SimArray:
    return SimArray(x, MOMENTUM)


class _Observer:
    """Time-dependent origin, velocity convention and component axes."""

    def __init__(
        self, samples: Samples, center: Any, frame_velocity: Any, basis: Any, omega: Any, step: np.ndarray
    ) -> None:
        n = len(samples.snapshots)
        self.centers = samples.centers(center)
        self.center_jumps = np.zeros(n - 1, dtype=bool)
        if samples.periods is not None:
            delta = np.diff(self.centers / samples.periods[:, None], axis=0)
            self.center_jumps = np.any(np.abs(delta) >= 0.5, axis=1)
        self.bulk = series(frame_velocity, SPEED, "frame_velocity", n)
        self.spin = series(omega, FREQUENCY, "omega", n)
        self.axes = series(np.eye(3) if basis is None else basis, "1", "basis", n, matrix=True)
        gram = self.axes @ self.axes.swapaxes(1, 2)
        if not np.allclose(gram, np.eye(3), rtol=0, atol=1e-10) or np.any(np.linalg.det(self.axes) < 0):
            raise ValueError("basis requires right-handed orthonormal rows.")
        self.shift = np.diff(self.centers, axis=0) - step[:, None] * _average(self.bulk)
        self.boost = np.diff(self.bulk, axis=0)

    def express(self, values: np.ndarray) -> SimArray:
        """A proper change of basis preserves vector norms even under a half turn."""
        return _amount(np.einsum("ijk,ik->ij", self.axes[1:], values))


class _Endpoints:
    """Accumulate moments over adjacent observations, retaining at most two particle views."""

    def __init__(
        self, samples: Samples, observer: _Observer, fixed: np.ndarray | None, volume: bool, kicks: Impulses
    ) -> None:
        n = len(samples.snapshots)
        orbital = np.full((n, 3), np.nan)
        offset = np.full_like(orbital, np.nan)
        self.counts = np.full(n, -1, dtype=int)
        self.masses = np.full(n, np.nan)
        self.coverage = np.full(n, np.nan)
        self.changes_by_id = {k: np.full(n - 1, -1, dtype=int) for k in ("matched", "entered", "exited", "image_jumps")}
        self.center_jumps = observer.center_jumps
        self.kick_support = kicks.supported
        self.moments = {k: np.full((n - 1, 3), np.nan) for k in ("mass_change", "incoming", "outgoing", "translation")}
        self.gravity = np.full((n - 1, len(samples.sources), 3), np.nan)
        axes = observer.axes
        previous = None
        for i in range(n):
            current = samples.read(i, fixed, observer.centers[i], observer.bulk[i])
            if current is not None:
                self.counts[i] = len(current.ids)
                self.masses[i] = current.mass.sum()
                if fixed is not None:
                    self.coverage[i] = self.counts[i] / len(fixed)
                orbital[i] = current.mass @ current.angular()
                r = current.position
                offset[i] = -axes[i] @ (current.mass @ np.cross(r, np.cross(observer.spin[i], r)))
                if previous is not None:
                    j = i - 1
                    change = changes(
                        previous, current, displacement_error=observer.shift[j], boost=observer.boost[j], surface=volume
                    )
                    for name, values in {**self.moments, **self.changes_by_id}.items():
                        values[j] = change[name]
                    self.gravity[j] = change["gravity"]
                    for log in kicks.logs.values():
                        log.measure(j, previous.ids[change["common_rows"]])
            previous = current
        self.membership = self.moments["incoming"] - self.moments["outgoing"]
        self.stock = np.einsum("ijk,ik->ij", axes, orbital) + offset
        # Δ(Q L) = Q₁ ΔL + ΔQ L₀. Only the second term is a change of axes.
        self.rotation = np.einsum("ijk,ik->ij", np.diff(axes, axis=0), orbital[:-1]) + np.diff(offset, axis=0)

    def balance(self, terms: Mapping[str, SimArray], fixed: bool) -> dict[str, Any]:
        delta = np.diff(self.stock, axis=0)
        predicted = np.sum([np.asarray(t) for t in terms.values()], axis=0)
        valid = np.isfinite(delta).all(axis=1) & np.isfinite(predicted).all(axis=1)
        valid &= self.kick_support & ~self.center_jumps & (self.changes_by_id["image_jumps"] == 0)
        if fixed:
            valid &= (self.coverage[:-1] == 1) & (self.coverage[1:] == 1)
        predicted[~valid] = np.nan
        residual = delta - predicted
        scale = np.linalg.norm(delta, axis=1) + sum(np.linalg.norm(np.asarray(t), axis=1) for t in terms.values())
        relative = np.divide(np.linalg.norm(residual, axis=1), scale, out=np.full(len(delta), np.nan), where=scale > 0)
        return {
            "delta": _amount(delta),
            "predicted": _amount(predicted),
            "residual": _amount(residual),
            "relative_residual": relative,
            "valid": valid,
        }


def angular_momentum_budget(
    source: Any,
    times: Any,
    *,
    mode: str = "lagrangian",
    ids: Any = None,
    label: str | None = None,
    fluxes: Any = None,
    flux_label: str | None = None,
    torques: Mapping[str, Any] | None = None,
    impulses: Mapping[str, Any] | None = None,
    center: Any = None,
    box_size: Any = None,
    frame_velocity: Any = (0.0, 0.0, 0.0),
    basis: Any = None,
    omega: Any = (0.0, 0.0, 0.0),
) -> AngularMomentumBudget:
    """Audit changes in angular momentum over consecutive sampled intervals.

    Parameters
    ----------
    source : ParticleTrajectories, mapping, sequence or StudyTable
        Supply tracks or ParticleSample values with mass and measured velocity
        (include_velocity=True), or TorqueResult values with id_field set.
        Map samples by snapshot number. Use None for gaps. A sequence uses
        positional numbers. All inputs share inertial axes.
    times : array-like or mapping
        Increasing physical times in Myr, one per ordered epoch including gaps.
        A mapping is keyed by snapshot number.
    mode : {"lagrangian", "eulerian"}, default "lagrangian"
        Follow a fixed set of IDs or measure everyone in each volume selection.
    ids : sequence of int, optional
        Fixed cohort. Defaults to the track queries or the first available
        torque sample. Omit for a spatial budget.
    label : str, optional
        Required for a StudyTable with a branch timeline.
    fluxes : mapping, sequence or StudyTable, optional
        Eulerian surface budgets by snapshot or in increasing snapshot order.
        Include None for missing measurements. Supply angular_momentum_flux or
        surface_transport measurements with outward normals. Their minus net
        replaces the endpoint membership term. Raw transport assumes zero boost, and
        zero origin if absent. It has no mesh verification.
    flux_label : str, optional
        Column for a surface StudyTable. If only this label is given, read
        the surface column from the particle table.
    torques : mapping, optional
        Named additional total torque rates (N, 3) with units. Supply rates
        in inertial components about the translating origin.
    impulses : mapping, optional
        Named recorded total angular momentum contributions (N-1, 3) with
        units in the same axes. Each replaces the same named estimate.
        Use "boundary" for the signed change inside a control volume. This
        selects full-volume rates even without sampled fluxes.
        A force channel may instead supply a kick log with physical time,
        mass, lever and delta_velocity columns. Include integer ids for
        persistent particles or an inside mask at each kick for a full volume.
        Optional Boolean complete flags cover one or all time intervals.
    center : array-like, optional
        One origin or a series (N, 3) in kpc for tracks, default zero. Torque
        results already specify origins. Use a continuous path across seams
        equivalent to the measured centers modulo the box.
    box_size : length or array-like, optional
        For tracks, a cubic period in kpc or one per epoch. Wrap levers about
        the origin using the nearest image. Torque results supply their own
        periods. Half-box jumps invalidate the interval. Finer sampling may
        still be needed to detect complete wraps.
    frame_velocity : array-like, optional
        Translating origin velocity in km/s, constant or (N, 3), default zero.
    basis : array-like, optional
        Right-handed orthonormal rows in inertial components, (3, 3) or
        (N, 3, 3). Defaults to fixed input axes.
    omega : array-like, optional
        Angular velocity in input axes in km/s/kpc, constant or (N, 3).
        Supply to measure co-rotating velocities. Zero keeps physical velocities.

    Returns
    -------
    AngularMomentumBudget
        Stocks and changes in Msol kpc km/s, named interval contributions,
        source quadrature, coverage, gap reasons, receipts and unassigned residual.
        Array order follows increasing snapshot number.

    See Also
    --------
    GravitationalTorque : Record gravity and exact target IDs at one epoch.
    AngularMomentumFlux : Measure a moving boundary and optional stresses.

    Notes
    -----
    Integrate instantaneous torques with endpoint trapezoids. Supplied impulses
    are already integrated or summed as m r cross delta_velocity on (t0, t1].
    A log with no events in an interval requires an explicit complete flag
    to interpret the empty sum as zero. False flags invalidate the interval.
    A fixed cohort requires every requested member on
    both sides. An Eulerian budget without surface data uses observed entries
    and exits and applies rates to persistent members. When using surface data,
    common-ID mass changes are diagnostic only. Supply an explicit mass source
    if known. Translation accounts for origin acceleration and the displacement
    left after integrating the boost. Rotation uses the finite product rule on
    the reported components, including the co-rotating velocity correction once.
    All interval channels are expressed in the final basis of that interval.
    The result does not assign a cause to non-closure.

    Examples
    --------
    For ParticleTrajectories named tracks with mass in physical units, use
    5 Myr between outputs when that is the known physical cadence.

    >>> import numpy as np
    >>> from pynbodyext.properties import angular_momentum_budget
    >>> b = angular_momentum_budget(tracks, times=5 * np.arange(len(tracks.snapshots)))
    >>> assert len(b.residual) == len(tracks.snapshots) - 1
    """
    samples = Samples(source, label, box_size)
    time = times_myr(times, samples.snapshots)
    n = len(time)
    dt = np.diff(time)
    step = dt * KPC_PER_MYR
    if flux_label is not None and fluxes is None:
        fluxes = source
    volume = fluxes is not None or (isinstance(impulses, Mapping) and "boundary" in impulses)
    kicks = Impulses(impulses, times if isinstance(times, SimArray) else time, volume)
    recorded = kicks.totals
    fixed = _cohort(samples, mode, ids, volume)
    observer = _Observer(samples, center, frame_velocity, basis, omega, step)
    measured, coverage = surface_rates(fluxes, flux_label, samples, observer.centers, observer.bulk)
    rates = channels(torques, n, TORQUE)
    if samples.sources and "gravity" in rates:
        raise ValueError("Gravity rates are already supplied by TorqueResult.")
    if not volume and "mass" in rates:
        raise ValueError("The common-ID mass contribution is already included.")
    if rates.keys() & measured.keys():
        raise ValueError("A surface stress channel was supplied twice.")
    rates.update(measured)
    endpoints = _Endpoints(samples, observer, fixed, volume, kicks)
    integrated = {name: _average(rate) * step[:, None] for name, rate in rates.items()}
    gravity = endpoints.gravity * step[:, None, None]
    if samples.sources:
        integrated["gravity"] = gravity.sum(axis=1)
    applied = dict(integrated)
    if not volume:
        applied["mass"] = endpoints.moments["mass_change"]
        if fixed is None:
            applied["boundary"] = endpoints.membership
    applied.update(recorded)
    applied["translation"] = endpoints.moments["translation"]
    terms = {key: observer.express(value) for key, value in applied.items()}
    terms["rotation"] = _amount(endpoints.rotation)
    boundary = "membership" if fixed is None else "none"
    if volume:
        boundary = "impulse" if "boundary" in recorded else "surface"
    return AngularMomentumBudget(
        mode=mode,
        snapshots=samples.snapshots,
        time=SimArray(time.copy(), "Myr"),
        dt=SimArray(dt, "Myr"),
        id_field=samples.id_field,
        ids=None if fixed is None else tuple(map(int, fixed)),
        count=endpoints.counts,
        mass=SimArray(endpoints.masses, "Msol"),
        angular_momentum=_amount(endpoints.stock),
        terms=terms,
        coverage=endpoints.coverage,
        reasons=samples.reasons,
        receipts=samples.receipts,
        center=SimArray(observer.centers.copy(), "kpc"),
        box_size=None if samples.periods is None else SimArray(samples.periods.copy(), "kpc"),
        center_jumps=observer.center_jumps,
        frame_velocity=SimArray(observer.bulk.copy(), SPEED),
        displacement_error=SimArray(observer.shift, "kpc"),
        basis=observer.axes.copy(),
        omega=SimArray(observer.spin.copy(), FREQUENCY),
        membership=observer.express(endpoints.membership),
        incoming=observer.express(endpoints.moments["incoming"]),
        outgoing=observer.express(endpoints.moments["outgoing"]),
        mass_change=observer.express(endpoints.moments["mass_change"]),
        boundary_method=boundary,
        kick_coverage=kicks.coverage,
        gravity_samples=samples.gravity_metadata(),
        quadrature={k: observer.express(v) for k, v in integrated.items()},
        impulses={k: observer.express(v) for k, v in recorded.items()},
        gravity_by_source={name: observer.express(gravity[:, j]) for j, name in enumerate(samples.sources)},
        **coverage,
        **endpoints.changes_by_id,
        **endpoints.balance(terms, fixed is not None),
    )
