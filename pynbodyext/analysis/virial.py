"""Detached tensor virial measurements and shared particle reductions."""

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels.neighbourhood import in_compact_chart
from pynbodyext.kernels.orbit_units import ACCELERATION, FREQUENCY, SPEED, physical, vectors
from pynbodyext.kernels.virial import (
    ENERGY,
    INERTIA,
    RATE,
    centered,
    frobenius,
    moment,
    observer,
    principal_axes,
    vector,
)
from pynbodyext.util.arrays import integer_ids, match_ids, scalar_in_units
from pynbodyext.util.camera import alignment_basis

from .torque import TorqueResult

__all__ = ["VirialResult", "tensor_virial"]


class VirialResult(Measurement):
    """Report signed particle tensor moments in one physical observer frame.

    Attributes
    ----------
    I, I_dot, K : SimArray
        Second mass moment, material time derivative at fixed masses and
        kinetic tensor. Shapes (3, 3), units Msol kpc², Msol kpc km/s and
        Msol (km/s)².
    sources, W, W_total : tuple and SimArray
        Ordered names, symmetric force moments (source, 3, 3) and their sum
        in Msol (km/s)². Each source acts on the same target rows.
    frame_terms, residual, relative_residual : mapping, SimArray and float
        Observer contributions, signed 2K + W_total + observer terms and
        its Frobenius norm divided by the sum of the individual norms.
        The ratio is NaN for zero scale.
    traces, principal, projected : Measurement
        Trace, eigensystem and quadratic form along axis for each tensor.
        Eigenvalues ascend, directions are columns. A false resolved flag
        indicates that roundoff alone can mix the corresponding directions.
    frame, center, frame_velocity, frame_acceleration : str and SimArray
        Observer and physical origin, velocity and acceleration in kpc,
        km/s and (km/s)²/kpc. Input axes coincide at the measurement instant.
    count, mass, gravity : int, SimArray and Measurement
        Target count, total mass in Msol and source coverage and solver metadata.
        For particle solves, gravity.boundary and gravity.solver_info identify
        the numerical model. The compact flag describes the original joint
        selection, including all sources. A strictly periodic field needs
        only a compact receiver chart for the force moment.
        For adaptive potentials, gravity.potential_quality records the fit
        decision, in_sample_count and in_sample_mass per adaptive source.
    ids, particle_mass : sequence or None, SimArray or None
        Optional exact target IDs and individual masses in query order.

    See Also
    --------
    TensorVirial : Measure live snapshots.
    tensor_virial : Reduce arrays with supplied physical accelerations.

    Notes
    -----
    W is a force moment. Its trace need not equal potential energy.
    Even an exactly stationary figure in a rotating frame can have nonzero
    residual in the inertial frame. No equilibrium decision is made.

    Examples
    --------
    >>> from pynbodyext.properties import VirialResult, tensor_virial
    >>> r = tensor_virial([[1, 0, 0]], [[0, 1, 0]], [1], [[-1, 0, 0]], frame="inertial")
    >>> assert isinstance(r, VirialResult) and r.traces.residual == 0
    >>> assert r.residual[0, 0] == -1
    """

    if TYPE_CHECKING:
        I: SimArray
        I_dot: SimArray
        K: SimArray
        W: SimArray
        W_total: SimArray
        residual: SimArray
        scale: SimArray
        relative_residual: float
        frame: str
        center: SimArray
        frame_velocity: SimArray
        frame_acceleration: SimArray
        coordinates: str
        input_velocity: str
        velocity_convention: str
        omega: SimArray
        omega_dot: SimArray
        axis: np.ndarray
        sources: tuple[str, ...]
        source_acceleration: SimArray
        frame_terms: dict[str, SimArray]
        count: int
        positive_count: int
        mass: SimArray
        ids: np.ndarray | tuple[int, ...] | None
        particle_mass: SimArray | None
        id_field: str | None
        gravity: Measurement
        traces: Measurement
        projected: Measurement
        principal: Measurement

    @classmethod
    def from_torque(
        cls,
        value: TorqueResult,
        *,
        ids: Any = None,
        frame: str = "com",
        frame_velocity: Any = None,
        frame_acceleration: Any = None,
        omega: Any = None,
        omega_dot: Any = None,
        independent_sources: bool = False,
    ) -> "VirialResult":
        """Reuse a tracked torque measurement without evaluating gravity again.

        Parameters
        ----------
        value : TorqueResult
            Complete result with physical position levers, mass, acceleration
            and velocity. The torque origin supplies the chart centre.
        ids : sequence of int, optional
            Select tracked targets in this exact order. All must be present
            and distinct. The force sources stay fixed. Accuracy checks
            refer to the parent selection.
        frame : str, default "com"
            Observer as in tensor_virial.
        frame_velocity, frame_acceleration, omega, omega_dot : array-like, optional
            Physical observer data as in tensor_virial.
        independent_sources : bool, default False
            Confirm that fitted fields and other contributions are disjoint.

        Returns
        -------
        VirialResult
            Detached moments with the measured source and accuracy metadata.
        """
        if not isinstance(value, TorqueResult):
            raise TypeError("Supply a TorqueResult measured with id_field.")
        if value.get("velocity") is None:
            raise ValueError("Missing velocity. Measure GravitationalTorque with id_field.")
        fields = (
            "sources",
            "smooth",
            "source_count",
            "source_mass",
            "source_overlap",
            "uncovered_sources",
            "uncovered_targets",
            "compact",
            "box_size",
            "method",
            "theta",
            "kernel",
            "leaf_capacity",
            "multipole_order",
            "softening_range",
            "check_indices",
            "errors",
            "overlap",
        )
        gravity = {name: value[name] for name in fields}
        # Older archives predate periodic solvers and have no method diagnostics.
        for key in ("boundary", "check_method", "solver_info"):
            if key in value:
                gravity[key] = value[key]
        gravity.update(transformed=value.get("transformed"), repeated_component=value.get("repeated_component"))
        for name in ("position", "mass", "velocity", "acceleration", "center"):
            if not units.has_unit(value[name]):
                raise ValueError(f"TorqueResult requires physical units on {name}.")
        if value.mass.ndim != 1 or any(value[k].shape != (len(value.mass), 3) for k in ("position", "velocity")):
            raise ValueError("Expected a complete position and velocity vector per torque target.")
        acceleration = value.acceleration
        if acceleration.shape != (len(value.sources), len(value.mass), 3):
            raise ValueError("Expected one acceleration vector per source and target.")
        rows: Any = slice(None)
        tracked = value.ids
        if tracked is not None and len(tracked) != len(value.mass):
            raise ValueError("Expected one ID per torque target.")
        if ids is not None:
            if tracked is None:
                raise ValueError("A subset requires measured target IDs.")
            integer_ids(ids, "ids", unique=True)
            rows, hits = match_ids(tracked, ids)
            if len(hits) != len(ids):
                raise ValueError("All requested IDs must be present in the torque targets.")
            tracked = tracked[rows]
            gravity["parent_count"] = len(value.mass)
            gravity["overlap"] = None
            gravity["uncovered_targets"] += len(value.mass) - len(rows)
        if "potential_quality" in value:
            gravity["potential_quality"] = value.potential_quality
            gravity["in_sample_bounds"] = {k: mask[rows] for k, mask in value.in_sample_bounds.items()}
        return reduce_virial(
            vectors(value.position[rows], "kpc", "position"),
            value["velocity"][rows],
            value.mass[rows],
            (field[rows] for field in acceleration),
            center=vector(value.center, "kpc", "center"),
            axis=value.axis,
            gravity=gravity,
            ids=tracked,
            id_field=value["id_field"],
            frame=frame,
            independent_sources=independent_sources,
            motion=observer(frame, frame_velocity, frame_acceleration, omega, omega_dot),
        )


def _diagnostics(tensors: Mapping[str, SimArray], axis: np.ndarray) -> dict[str, Measurement]:
    traces, principal, projected = Measurement(), Measurement(), Measurement()
    for name, tensor in tensors.items():
        a = np.asarray(tensor)
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite virial tensor {name}.")
        traces[name] = SimArray(np.trace(a, axis1=-2, axis2=-1), tensor.units)
        projected[name] = SimArray(axis @ a @ axis, tensor.units)
        values, directions, resolved = principal_axes(a)
        principal[name] = Measurement(
            eigenvalues=SimArray(values, tensor.units), directions=directions, resolved=resolved
        )
    return {"traces": traces, "projected": projected, "principal": principal}


def _force_moments(
    names: tuple[str, ...], accelerations: Iterable[Any], r: np.ndarray, m: np.ndarray, frame: str
) -> tuple[np.ndarray, np.ndarray]:
    work = np.empty((len(names), 3, 3))
    mean = np.empty((len(names), 3))
    for j, field in zip(range(len(names)), accelerations, strict=True):
        a = vectors(field, ACCELERATION, "acceleration")
        if a.shape != r.shape:
            raise ValueError("Expected one physical acceleration per source and target.")
        if frame == "com":
            a, mean[j] = centered(a, m)
        else:
            mean[j] = m @ a / m.sum()
        work[j] = moment(r, a, m)
    return work, mean


def _validate_gravity(gravity: dict[str, Any], independent_sources: bool, levers: np.ndarray) -> tuple[str, ...]:
    """Require an auditable source partition before forming a total."""
    names = tuple(gravity["sources"])
    if not names or any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("Supply distinct nonempty source names.")
    if gravity.get("source_overlap") or gravity.get("repeated_component"):
        raise ValueError("Overlapping sources or a repeated model component would double count gravity.")
    if not isinstance(independent_sources, bool):
        raise ValueError("independent_sources must be Boolean.")
    opaque = any(gravity.get("smooth", ())) or gravity["method"] == "supplied"
    if len(names) > 1 and opaque and not independent_sources:
        raise ValueError("Confirm independent_sources=True only after excluding common mass from these sources.")
    if gravity.get("boundary") == "periodic":
        # The force already includes every image. Test the actual receiving
        # rows before COM subtraction, including ID subsets of a saved field.
        period = scalar_in_units(gravity["box_size"], "kpc", "box_size")
        if not in_compact_chart(levers, period):
            raise ValueError("Choose a compact receiver chart for a periodic virial tensor.")
    elif gravity.get("compact") is False:
        raise ValueError("Choose a compact common chart or unwrap before measuring a virial tensor.")
    return names


def reduce_virial(
    levers: np.ndarray,
    velocity: Any,
    mass: Any,
    accelerations: Iterable[Any],
    *,
    center: np.ndarray,
    axis: np.ndarray,
    gravity: dict[str, Any],
    ids: Any,
    id_field: str | None,
    frame: str,
    independent_sources: bool,
    motion: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> VirialResult:
    """Consume one physical acceleration field at a time in the input chart."""
    names = _validate_gravity(gravity, independent_sources, levers)

    m = physical(mass, "Msol", "mass")
    if m.shape != (len(levers),) or np.any(m < 0) or not 0 < m.sum() < np.inf:
        raise ValueError("Supply one nonnegative mass per target with positive finite total.")
    if "potential_quality" in gravity:
        bounds = gravity.pop("in_sample_bounds")
        quality = {}
        for name, decision in gravity["potential_quality"].items():
            mask = np.asarray(bounds[name])
            if name not in names or mask.shape != m.shape or mask.dtype.kind != "b":
                raise ValueError("Expected a Boolean coverage mask for each adaptive source and target.")
            quality[name] = Measurement(
                decision, in_sample_count=int(mask.sum()), in_sample_mass=SimArray(m[mask].sum(), "Msol")
            )
        gravity["potential_quality"] = quality
    if ids is not None:
        ids = integer_ids(ids, "ids", unique=True).copy()
        if len(ids) != len(m) or not isinstance(id_field, str) or not id_field.strip():
            raise ValueError("Supply one unique ID per target and its id_field.")
        if ids.dtype.kind == "O":
            ids = tuple(ids.tolist())
    if velocity is None:
        raise ValueError("Physical velocity is required.")
    v = vectors(velocity, SPEED, "velocity")
    if levers.shape != (len(m), 3) or v.shape != levers.shape:
        raise ValueError("Expected one position and velocity per target.")
    chart_center = center.copy()
    bulk, acceleration, spin, spin_dot = motion
    if frame == "com":
        r, offset = centered(levers, m)
        center = center + offset
        u, bulk = centered(v, m)
    else:
        r = levers
        u = v - bulk
    terms: dict[str, np.ndarray] = {}
    if frame in ("translating", "rotating"):
        terms["translation"] = -moment(r, np.broadcast_to(acceleration, r.shape), m)
    if frame == "rotating":
        pattern = np.cross(spin, r)
        u -= pattern
        terms["coriolis"] = -2 * moment(r, np.cross(spin, u), m)
        terms["centrifugal"] = -moment(r, np.cross(spin, pattern), m)
        terms["euler"] = -moment(r, np.cross(spin_dot, r), m)

    kinetic = moment(u, u, m)
    work, mean = _force_moments(names, accelerations, r, m, frame)
    if frame == "com":
        acceleration = mean.sum(axis=0)
    total = work.sum(axis=0)
    balance = kinetic + total + sum(terms.values())
    scale = sum(float(frobenius(t)) for t in (kinetic, *work, *terms.values()))
    tensors = {
        "I": SimArray(moment(r, r, m), INERTIA),
        "I_dot": SimArray(2 * moment(r, u, m), RATE),
        "K": SimArray(0.5 * kinetic, ENERGY),
        "W": SimArray(work, ENERGY),
        "W_total": SimArray(total, ENERGY),
        "residual": SimArray(balance, ENERGY),
    }
    return VirialResult(
        **tensors,
        **_diagnostics(tensors, axis),
        scale=SimArray(scale, ENERGY),
        relative_residual=float(frobenius(balance) / scale) if scale else np.nan,
        frame=frame,
        coordinates="physical xyz",
        input_velocity="physical",
        velocity_convention="rotating" if frame == "rotating" else "physical",
        center=SimArray(center.copy(), "kpc"),
        frame_velocity=SimArray(bulk, SPEED),
        frame_acceleration=SimArray(acceleration, ACCELERATION),
        omega=SimArray(spin, FREQUENCY),
        omega_dot=SimArray(spin_dot, "km^2 s^-2 kpc^-2"),
        axis=np.array(axis, copy=True),
        source_acceleration=SimArray(mean, ACCELERATION),
        frame_terms={name: SimArray(value, ENERGY) for name, value in terms.items()},
        count=len(m),
        positive_count=int(np.count_nonzero(m)),
        mass=SimArray(m.sum(), "Msol"),
        ids=ids,
        particle_mass=SimArray(m.copy(), "Msol") if ids is not None else None,
        id_field=id_field if ids is not None else None,
        sources=names,
        gravity=Measurement(
            deepcopy(gravity), independent_sources=independent_sources, chart_center=SimArray(chart_center, "kpc")
        ),
    )


def tensor_virial(
    position: Any,
    velocity: Any,
    mass: Any,
    acceleration: Any,
    *,
    frame: str = "com",
    center: Any = (0, 0, 0),
    axis: Any = (0, 0, 1),
    frame_velocity: Any = None,
    frame_acceleration: Any = None,
    omega: Any = None,
    omega_dot: Any = None,
    ids: Any = None,
    id_field: str = "iord",
    independent_sources: bool = False,
) -> VirialResult:
    """Measure a particle virial tensor from physical arrays and supplied gravity.

    Parameters
    ----------
    position, velocity : array-like
        (N, 3) unwrapped particle positions in kpc and physical velocities
        in km/s, including bulk motion. Never supply co-rotating velocities.
    mass : array-like
        N nonnegative masses in Msol with positive total.
    acceleration : array-like or mapping
        (N, 3) gravitational accelerations in (km/s)²/kpc or a labelled
        mapping of such arrays. Exclude frame and hydrodynamic forces.
    frame : {"com", "inertial", "translating", "rotating"}, default "com"
        Target mass centre, inertial observer, accelerating translation
        or rotating axes. The latter include apparent accelerations.
    center : array-like, default (0, 0, 0)
        Physical chart origin in kpc. The com frame recentres the chart.
    axis : array-like, default (0, 0, 1)
        Nonzero direction for quadratic projections in the input axes.
    frame_velocity, frame_acceleration : array-like, optional
        Origin velocity in km/s and acceleration in (km/s)²/kpc. Default
        zero outside com. A translating frame requires its acceleration.
    omega, omega_dot : array-like, optional
        Angular velocity in km/s/kpc and derivative in (km/s/kpc)², in
        input axes. Only rotating accepts these and requires omega.
    ids : array-like, optional
        Unique exact integer identifiers for constant-mass cohort histories.
    id_field : str, default "iord"
        Identifier namespace when ids are supplied.
    independent_sources : bool, default False
        Confirm disjoint contributions when supplying multiple fields.

    Returns
    -------
    VirialResult
        Signed physical moments and diagnostics in input xyz component order.

    See Also
    --------
    TensorVirial : Select particles and compute gravity from a snapshot.

    Notes
    -----
    With sym(A) = (A + Aᵀ)/2, I = Σm rrᵀ, I_dot = 2 sym Σm ruᵀ,
    K = Σm uuᵀ/2, W = sym Σm raᵀ. In the com frame subtract mass means
    from positions, velocities and accelerations. Use the material
    derivative of r for u. Supply already physical coordinate conventions.

    Examples
    --------
    >>> from pynbodyext.properties import tensor_virial
    >>> r = tensor_virial([[0, 0, 0], [2, 0, 0]], [[0, 0, 0]] * 2, [1, 1], [[1, 0, 0], [-1, 0, 0]])
    >>> assert r.I[0, 0] == 2 and r.W_total[0, 0] == -2
    """
    fields = dict(acceleration) if isinstance(acceleration, Mapping) else {"gravity": acceleration}
    if len(fields) > 1 and len({id(field) for field in fields.values()}) != len(fields):
        raise ValueError("A repeated acceleration field would double count a supplied source.")
    origin = vector(center, "kpc", "center")
    return reduce_virial(
        vectors(position, "kpc", "position") - origin,
        velocity,
        mass,
        fields.values(),
        center=origin,
        axis=alignment_basis(axis)[0],
        gravity={"sources": tuple(fields), "method": "supplied", "uncovered_sources": None},
        ids=ids,
        id_field=id_field,
        frame=frame,
        independent_sources=independent_sources,
        motion=observer(frame, frame_velocity, frame_acceleration, omega, omega_dot),
    )
