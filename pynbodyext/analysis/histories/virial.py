"""Physical time derivatives and equation-of-motion checks for measured mass moments."""

from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.analysis.torque import TorqueResult
from pynbodyext.analysis.virial import VirialResult, tensor_virial
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.orbit_units import ACCELERATION, KPC_PER_MYR, SPEED, physical
from pynbodyext.kernels.virial import ENERGY, INERTIA, RATE, centered, differentiate, frobenius, moment
from pynbodyext.util.arrays import integer_ids, match_ids, scalar_in_units

from ._angular import basis_series
from .timeline import SnapshotAxis, snapshot_axis, timeline_values
from .trajectories import ParticleTrajectories, assemble_tracks, validate_tracks

__all__ = ["virial_history", "eulerian_history"]


def _column(value: Any, unit: str, name: str) -> np.ndarray:
    if not units.has_unit(value):
        raise ValueError(f"Measured {name} requires physical units.")
    return physical(value, unit, name)


def _sample_frames(
    tracks: ParticleTrajectories, acceleration_fields: tuple[str, str, str] | None
) -> dict[int, Measurement]:
    """Reduce only observed rows. Without forces, preserve kinematics alone."""
    validate_tracks(tracks, unique=True, require_mass=True)
    if tracks.velocity is None:
        raise ValueError("Virial derivatives require physical velocity. Enable include_velocity on ParticleSample.")
    if acceleration_fields is not None and (
        not isinstance(acceleration_fields, (tuple, list))
        or len(set(acceleration_fields)) != 3
        or len(acceleration_fields) != 3
        or not all(k in tracks.fields for k in acceleration_fields)
    ):
        raise ValueError("Choose three distinct sampled acceleration_fields in xyz order.")
    frames: dict[int, Measurement] = {}
    for i, snap in enumerate(tracks.snapshots):
        if tracks.reasons[i] is not None:
            continue
        keep = tracks.present[i]
        ids = tuple(tracks.ids[k] for k in np.flatnonzero(keep))
        mass = _column(tracks.fields["mass"][i, keep], "Msol", "mass")
        if (mass < 0).any():
            raise ValueError("Particle masses must be nonnegative.")
        data = Measurement(ids=ids, id_field=tracks.id_field, particle_mass=SimArray(mass, "Msol"), frame="com")
        frames[snap] = data
        if not mass.sum():
            continue
        pos = _column(tracks.position[i, keep], "kpc", "position")
        vel = _column(tracks.velocity[i, keep], SPEED, "velocity")
        if acceleration_fields is not None:
            force = np.column_stack([_column(tracks.fields[k][i, keep], ACCELERATION, k) for k in acceleration_fields])
            frames[snap] = tensor_virial(pos, vel, mass, force, ids=ids, id_field=tracks.id_field)
        else:
            r, center = centered(pos, mass)
            u, bulk = centered(vel, mass)
            data.update(
                I=SimArray(moment(r, r, mass), INERTIA),
                I_dot=SimArray(2 * moment(r, u, mass), RATE),
                K=SimArray(0.5 * moment(u, u, mass), ENERGY),
                center=SimArray(center, "kpc"),
                frame_velocity=SimArray(bulk, SPEED),
            )
    return frames


def _frames(
    source: Any,
    label: str | None,
    acceleration_fields: tuple[str, str, str] | None,
    times: Mapping[int, float],
    max_gap: int | None,
) -> tuple[dict[int, Any], SnapshotAxis, Any]:
    tracks = None
    if isinstance(source, ParticleTrajectories):
        if label is not None:
            raise ValueError("Use label only with a StudyTable.")
        tracks = source
    else:
        frames, reasons, refs = timeline_values(source, label)
        first = frames[min(frames)]
        if isinstance(first, (VirialResult, TorqueResult)):
            if acceleration_fields is not None:
                raise ValueError("acceleration_fields applies only to ParticleSample.")
            if any(not isinstance(x, type(first)) for x in frames.values()):
                raise ValueError("Do not mix measurement types on one timeline.")
            if isinstance(first, TorqueResult):
                frames = {s: VirialResult.from_torque(cast("TorqueResult", x)) for s, x in frames.items()}
            snaps = tuple(sorted(frames.keys() | reasons.keys()))
            axis = snapshot_axis(
                snaps, tuple(reasons.get(s) for s in snaps), tuple(refs.get(s) for s in snaps), times, max_gap
            )
            return frames, axis, frames[min(frames)]["ids"]
        tracks = assemble_tracks(frames, reasons, refs)
    axis = snapshot_axis(tracks.snapshots, tracks.reasons, tracks.refs, times, max_gap)
    return _sample_frames(tracks, acceleration_fields), axis, tracks.ids


def _membership(frames: Mapping[int, Any], axis: SnapshotAxis, ids: Any) -> Measurement:
    """Compare each observation with one declared cohort, preserving missing query IDs."""
    if ids is None or not len(ids):
        raise ValueError("Require a nonempty tracked cohort. Supply id_field when measuring particles.")
    cohort = tuple(map(int, integer_ids(ids, "ids", unique=True)))
    namespace = frames[min(frames)]["id_field"]
    n = len(axis.times)
    count, missing, extra, changed = np.full((4, n), -1, dtype=int)
    mass, drift, coverage = np.full((3, n), np.nan)
    reference = np.full(len(cohort), np.nan)
    for i, snap in enumerate(axis.snapshots):
        if (row := frames.get(snap)) is None:
            continue
        if row["ids"] is None or row["id_field"] != namespace:
            raise ValueError("Use a consistent tracked id_field across snapshots.")
        weights = _column(row["particle_mass"], "Msol", "particle_mass")
        if weights.shape != (len(row["ids"]),) or (weights < 0).any():
            raise ValueError("Require one nonnegative mass per tracked ID.")
        observed, query = match_ids(row["ids"], cohort)
        if "count" in row and (
            row["count"] != len(weights)
            or not np.isclose(weights.sum(), _column(row["mass"], "Msol", "mass"), rtol=1e-13, atol=0)
        ):
            raise ValueError("Inconsistent target count or mass in saved measurement.")
        count[i], mass[i] = len(weights), weights.sum()
        extra[i], missing[i] = len(weights) - len(query), len(cohort) - len(query)
        coverage[i] = len(query) / len(cohort)
        new = np.isnan(reference[query])
        reference[query[new]] = weights[observed[new]]
        delta = weights[observed] - reference[query]
        changed[i] = np.count_nonzero(delta)
        drift[i] = np.abs(delta).sum()
    return Measurement(
        ids=cohort,
        id_field=namespace,
        reference_mass=SimArray(reference, "Msol"),
        count=count,
        mass=SimArray(mass, "Msol"),
        coverage=coverage,
        missing_count=missing,
        extra_count=extra,
        changed_mass_count=changed,
        absolute_mass_change=SimArray(drift, "Msol"),
        cohort_valid=(missing == 0) & (extra == 0) & (changed == 0) & (mass > 0),
    )


def _observations(frames: Mapping[int, Any], axis: SnapshotAxis, basis: Any) -> Measurement:
    first = frames[min(frames)]
    frame = first["frame"]
    if frame not in ("com", "inertial"):
        raise ValueError("Compare only inertial or parallel-axis com measurements.")
    n = len(axis.times)
    axes = basis_series(basis, n)
    tensors = {k: np.full((n, 3, 3), np.nan) for k in ("I", "I_dot", "K", "residual")}
    center, velocity = np.full((2, n, 3), np.nan)
    names = tuple(next((x["sources"] for x in frames.values() if "sources" in x), ()))
    work = np.full((n, len(names), 3, 3), np.nan)
    scales = np.full(n, np.nan)
    metadata = []
    for i, snap in enumerate(axis.snapshots):
        row = frames.get(snap)
        metadata.append(None if row is None else row.get("gravity"))
        if row is None or "I" not in row:
            continue
        if row["frame"] != frame or row.get("velocity_convention", "physical") != "physical":
            raise ValueError("Do not change observers or mix rotating velocities in a virial history.")
        if basis is None and row.get("gravity", {}).get("transformed"):
            raise ValueError("An active snapshot transform requires an explicit basis in the common inertial frame.")
        if row.get("gravity", {}).get("box_size") is not None:
            raise ValueError("Use continuous unwrapped positions before measuring histories.")
        if tuple(row.get("sources", ())) != names:
            raise ValueError("Use consistent ordered sources for all epochs.")
        q = axes[i]
        center[i] = q.T @ _column(row["center"], "kpc", "center")
        velocity[i] = q.T @ _column(row["frame_velocity"], SPEED, "frame_velocity")
        for key, unit in (("I", INERTIA), ("I_dot", RATE), ("K", ENERGY), ("residual", ENERGY)):
            if key in row:
                value = _column(row[key], unit, key)
                if value.shape != (3, 3) or not np.allclose(value, value.T, rtol=1e-12, atol=0):
                    raise ValueError(f"Expected a symmetric tensor for {key}.")
                tensors[key][i] = q.T @ value @ q
        if names:
            work[i] = q.T @ _column(row["W"], ENERGY, "W") @ q
            scales[i] = _column(row["scale"], ENERGY, "scale")
    if frame == "inertial":
        start = axis.snapshots.index(min(frames))
        expected = center[start] + (axis.times - axis.times[start])[:, None] * (1000 * KPC_PER_MYR) * velocity[start]
        mask = np.isfinite(center).all(axis=1)
        if not np.allclose(velocity[mask], velocity[start], rtol=1e-12, atol=1e-12) or not np.allclose(
            center[mask], expected[mask], rtol=1e-12, atol=1e-10
        ):
            raise ValueError("Inertial histories require a constant boost and a consistent moving origin.")
    return Measurement(
        frame=frame,
        center=SimArray(center, "kpc"),
        frame_velocity=SimArray(velocity, SPEED),
        basis=axes.copy(),
        I=SimArray(tensors["I"], INERTIA),
        I_dot=SimArray(tensors["I_dot"], RATE),
        K=SimArray(tensors["K"], ENERGY),
        sources=names,
        W=SimArray(work, ENERGY),
        gravity_samples=tuple(metadata),
        rhs=SimArray(tensors["residual"], ENERGY),
        scale=SimArray(scales, ENERGY),
    )


def _clock(axis: SnapshotAxis, max_step_gyr: Any) -> Measurement:
    """Keep a measured right endpoint even when the preceding interval is too long."""
    breaks = np.array([reason == "snapshot_gap" for reason in axis.reasons])
    if max_step_gyr is not None:
        limit = scalar_in_units(max_step_gyr, "Gyr", "max_step_gyr")
        if limit <= 0:
            raise ValueError("max_step_gyr must be positive.")
        breaks[1:] |= np.diff(axis.times) > limit
    return Measurement(
        snapshots=axis.snapshots,
        times=SimArray(axis.times, "Gyr"),
        reasons=axis.reasons,
        breaks=breaks,
        receipts=tuple(ref.as_dict() if ref is not None else None for ref in axis.refs),
    )


def _physical_time(data: Measurement) -> np.ndarray:
    """Use kpc/(km/s) relative to the first supplied epoch."""
    ages = np.asarray(data["times"])
    return (ages - ages[np.isfinite(ages)][0]) * (1000 * KPC_PER_MYR)


def _derivatives(data: Measurement, supported: np.ndarray) -> None:
    """Attach independent position and velocity derivatives with a local resolution check."""
    t = _physical_time(data)
    d, error, count, condition = differentiate(t, np.asarray(data["I"]), supported, data["breaks"])
    rate = np.asarray(data["I_dot"])
    by_rate, _, _, _ = differentiate(t, rate, supported & np.isfinite(rate).all(axis=(1, 2)), data["breaks"])
    data.update(
        stencil_size=count,
        condition=condition,
        derivative_valid=count > 0,
        I_dot_numeric=SimArray(d[0], RATE),
        I_ddot=SimArray(d[1], ENERGY),
        I_dot_error=SimArray(error[0], RATE),
        I_ddot_error=SimArray(error[1], ENERGY),
        I_dot_difference=SimArray(d[0] - rate, RATE),
        I_ddot_from_rate=SimArray(by_rate[0], ENERGY),
        I_ddot_difference=SimArray(d[1] - by_rate[0], ENERGY),
    )


def _compare(data: Measurement, supported: np.ndarray) -> None:
    lhs = np.asarray(data["I_ddot"]) * 0.5
    rhs = np.asarray(data["rhs"])
    valid = supported & data["derivative_valid"] & np.isfinite(rhs).all(axis=(1, 2))
    residual = lhs - rhs
    residual[~valid] = np.nan
    scale = frobenius(lhs) + np.asarray(data["scale"])
    relative = np.divide(frobenius(residual), scale, out=np.full(len(lhs), np.nan), where=scale > 0)
    data.update(
        valid=valid,
        lhs=SimArray(lhs, ENERGY),
        comparison_scale=SimArray(scale, ENERGY),
        residual=SimArray(residual, ENERGY),
        relative_residual=relative,
    )


def virial_history(
    source: Any,
    times_gyr: Mapping[int, float],
    *,
    label: str | None = None,
    basis: Any = None,
    acceleration_fields: tuple[str, str, str] | None = None,
    max_snapshot_gap: int | None = None,
    max_step_gyr: Any = None,
) -> Measurement:
    """Compare mass-moment derivatives and instantaneous forces for a fixed cohort.

    Parameters
    ----------
    source : mapping, StudyTable or ParticleTrajectories
        Snapshot numbers mapped to tracked VirialResult, tracked TorqueResult
        or ParticleSample values. Give None for gaps. A sample needs physical
        mass and velocity. Use continuous physical coordinates. A StudyTable
        needs a branch timeline. Supply a common inertial orientation.
    times_gyr : mapping
        Increasing nonnegative physical ages by snapshot, in Gyr or convertible
        units. May omit ages only at missing frames.
    label : str, optional
        Study column, required only for a StudyTable.
    basis : array-like, optional
        Right-handed orthonormal input axes as rows in the common inertial
        system, shape (3, 3) or (epochs, 3, 3). Default assumes identical axes.
        Undo a known passive realignment with Qᵀ I Q. Never use spinning speeds.
    acceleration_fields : tuple of str, optional
        Sampled gravitational acceleration component names in xyz order.
        Without these a ParticleSample supplies only kinematics in the mass
        centre frame. Tracked torque values also use the mass centre.
    max_snapshot_gap : int, optional
        Break before a snapshot separated from the last by more outputs.
    max_step_gyr : float or quantity, optional
        Break on longer intervals, in Gyr or compatible physical time units.

    Returns
    -------
    Measurement
        Time-major I, I_dot, I_dot_numeric, I_ddot and I_ddot_from_rate,
        lhs = I_ddot/2, instantaneous rhs and residual = lhs minus rhs.
        The comparison_scale adds the lhs norm to the force scale. Tensors
        have trailing shape (3, 3). Units are Msol kpc², Msol kpc km/s and
        Msol (km/s)² for zero, one and two derivatives. Check cohort_valid,
        derivative_valid and valid separately. Missing tensors are NaN.
        Counts of missing, extra and mass-changing IDs are -1 at absent epochs.

    See Also
    --------
    TensorVirial : Set id_field for a tracked measurement.
    ParticleSample : Sample fixed queries, including their presence masks.

    Notes
    -----
    Compare with the first measured target list or the entire particle
    query. Check every ID against its first observed mass exactly. Individual
    masses may differ. Membership differences are observations, never fluxes.
    Three consecutive eligible samples give local quadratic derivatives.
    Five give quartic estimates and componentwise absolute differences from
    the quadratic estimates in I_dot_error and I_ddot_error. These are cadence
    indicators, not confidence intervals. Edges, gaps and ill-conditioned
    windows have no estimate. Compare the time derivative of measured I_dot
    independently. A valid comparison does not certify force completeness.

    Examples
    --------
    With tracked TensorVirial results a, b and c in common physical axes,

    >>> from pynbodyext.properties import virial_history
    >>> h = virial_history({1: a, 2: b, 3: c}, {1: 1.0, 2: 1.1, 3: 1.3})
    >>> assert h.I_ddot.shape == (3, 3, 3)
    """
    frames, axis, ids = _frames(source, label, acceleration_fields, times_gyr, max_snapshot_gap)
    data = _clock(axis, max_step_gyr)
    data.update(_membership(frames, axis, ids))
    data.update(_observations(frames, axis, basis))
    _derivatives(data, data["cohort_valid"])
    _compare(data, data["cohort_valid"])
    return data


def _volume_coverage(frames: Mapping[int, Any], snapshots: tuple[int, ...]) -> Measurement:
    """Summarize a fixed mesh and the supported area of each term without retaining face arrays."""
    n = len(snapshots)
    ratio, mass = np.full((2, n), np.nan)
    count = np.full(n, -1, dtype=int)
    coverage = Measurement({k: np.full(n, np.nan) for k in ("advection", "pressure_surface", "magnetic_surface")})
    mesh_ids = set()
    for i, snap in enumerate(snapshots):
        if (row := frames.get(snap)) is None:
            continue
        count[i] = row["particles"].count
        mass[i] = _column(row["particles"].mass, "Msol", "mass")
        ratio[i] = row["volume_ratio"]
        if (boundary := row["boundary"]) is not None:
            mesh_ids.add(boundary["mesh_id"])
            for key, item in boundary["coverage"].items():
                coverage[key][i] = item["coverage"]
    if len(mesh_ids) > 1:
        raise ValueError("Use the same fixed surface mesh at every epoch.")
    return Measurement(
        count=count,
        mass=SimArray(mass, "Msol"),
        volume_ratio=ratio,
        boundary_coverage=coverage,
        mesh_id=next(iter(mesh_ids), None),
    )


def eulerian_history(
    source: Any,
    times_gyr: Mapping[int, float],
    *,
    label: str | None = None,
    max_snapshot_gap: int | None = None,
    max_step_gyr: Any = None,
) -> Measurement:
    """Compare fixed-volume mass moments with gas stresses and a measured flux derivative.

    Parameters
    ----------
    source : mapping or StudyTable
        Snapshot numbers mapped to GasVirial or eulerian_virial measurements.
        Give None for gaps. Use the same stationary physical region, geometry,
        origin and inertial axes at every epoch. Active snapshot transforms
        are rejected because the mesh must stay fixed in physical space.
    times_gyr : mapping
        Physical time in Gyr for every measured epoch, strictly increasing.
    label : str, optional
        Column label for a StudyTable with a timeline.
    max_snapshot_gap : int, optional
        Break before snapshots separated by more than this index difference.
    max_step_gyr : scalar, optional
        Break at adjacent times farther apart than this many Gyr.

    Returns
    -------
    Measurement
        Time-major I, I_dot, I_ddot, outward inertia_flux, signed flux_term,
        partial_rhs, valid mask, missing reasons, lhs = I_ddot/2, residual
        = lhs minus rhs and comparison_scale including the lhs norm.
        Invalid comparisons have NaN residuals. Volume and surface terms
        are in Msol (km/s)². Inputs can have changing member IDs and masses.
        Inspect count, mass and the per-term area fractions in boundary_coverage.
        Missing observations have count -1. Unmeasured fractions are NaN.

    See Also
    --------
    virial_history : Compare constant-mass cohorts with no surface terms.

    Notes
    -----
    Use local three- and five-epoch stencils as for virial_history.
    Differentiate complete outward fluxes separately, adding minus one
    half of the result. flux_term_error measures absolute disagreement
    between stencils, where both exist. A valid comparison confirms the
    named inputs only. Inspect volume_ratio, coverage and convergence.

    Examples
    --------
    With three fixed-volume observations in common axes,

    >>> from pynbodyext.properties import eulerian_history
    >>> result = eulerian_history({1: a, 2: b, 3: c}, {1: 1.0, 2: 1.1, 3: 1.3})
    >>> assert result.inertia_flux.shape == (3, 3, 3)
    """
    frames, reasons, refs = timeline_values(source, label)
    if any(row.get("kind") != "eulerian" for row in frames.values()):
        raise ValueError("Supply fixed-volume Eulerian measurements.")
    snapshots = tuple(sorted(frames.keys() | reasons.keys()))
    axis = snapshot_axis(
        snapshots,
        tuple(reasons.get(s) for s in snapshots),
        tuple(refs.get(s) for s in snapshots),
        times_gyr,
        max_snapshot_gap,
    )
    data = _clock(axis, max_step_gyr)
    particles = {s: row["particles"] for s, row in frames.items()}
    if any(p.gravity.get("transformed") for p in particles.values()):
        raise ValueError("Measure the stationary mesh and volume in fixed axes without active transforms.")
    data.update(_observations(particles, axis, None))
    if data["frame"] != "inertial" or len({row["magnetized"] for row in frames.values()}) > 1:
        raise ValueError("Use a consistent inertial frame and magnetic model.")
    data.update(_volume_coverage(frames, snapshots))
    n = len(snapshots)
    flux, rate, partial = np.full((3, n, 3, 3), np.nan)
    scale = np.full(n, np.nan)
    missing: list[dict[str, str]] = []
    terms: dict[str, np.ndarray] = {}
    for i, snap in enumerate(snapshots):
        row = frames.get(snap)
        if row is None:
            missing.append({"measurement": reasons[snap]})
            continue
        missing.append(dict(row["missing"]))
        if row["inertia_flux"] is not None:
            flux[i] = _column(row["inertia_flux"], RATE, "inertia_flux")
            if row["mass_conserved"]:
                rate[i] = _column(row["I_dot"], RATE, "I_dot")
        partial[i] = _column(row["partial_rhs"], ENERGY, "partial_rhs")
        scale[i] = _column(row["scale"], ENERGY, "scale")
        for name, value in row["terms"].items():
            if name not in terms:
                terms[name] = np.full((n, 3, 3), np.nan)
            terms[name][i] = _column(value, ENERGY, name)
    data.update(material_rate=data["I_dot"], I_dot=SimArray(rate, RATE), inertia_flux=SimArray(flux, RATE))
    _derivatives(data, np.isfinite(np.asarray(data["I"])).all(axis=(1, 2)))
    d, error, flux_count, condition = differentiate(
        _physical_time(data), flux, np.isfinite(flux).all(axis=(1, 2)), data["breaks"]
    )
    terms["flux_term"] = -0.5 * d[0]
    for i in np.flatnonzero(flux_count):
        missing[i].pop("flux_derivative", None)
        partial[i] += terms["flux_term"][i]
        scale[i] += frobenius(terms["flux_term"][i])
    complete = np.array([not gaps for gaps in missing])
    rhs = partial.copy()
    rhs[~complete] = np.nan
    data.update(
        missing=tuple(missing),
        terms={k: SimArray(v, ENERGY) for k, v in terms.items()},
        flux_stencil_size=flux_count,
        flux_condition=condition,
        flux_term=SimArray(terms["flux_term"], ENERGY),
        flux_term_error=SimArray(0.5 * error[0], ENERGY),
        scale=SimArray(scale, ENERGY),
        partial_rhs=SimArray(partial, ENERGY),
        rhs=SimArray(rhs, ENERGY),
    )
    _compare(data, complete)
    return data
