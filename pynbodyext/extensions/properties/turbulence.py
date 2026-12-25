"""Local particle velocity gradients and two-point velocity statistics."""

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.fields import _read
from pynbodyext.extensions._shared.gas import resolve_shell_params
from pynbodyext.extensions._shared.neighbourhood import coordinates, minimum_image
from pynbodyext.util._integers import check_integer
from pynbodyext.util._particle_fields import _physical, check_field_names as _check_names, gas_scalar
from pynbodyext.util.arrays import increasing_edges as _boundaries

__all__ = ["FieldGradients", "LocalGasDynamics", "Turbulence", "VelocityStructureFunction"]

_BATCH = 65536
_GRADIENT_UNITS = "km s^-1 kpc^-1"


def _gradients(xyz: np.ndarray, fields: np.ndarray, neighbours: int, box: float | None) -> np.ndarray:
    """Fit all field components with one neighbour query and SVD per particle."""
    grad = np.full((len(xyz), fields.shape[1], 3), np.nan)
    if len(xyz) < 4:
        return grad
    tree = cKDTree(xyz, boxsize=box)
    k = min(int(neighbours), len(xyz) - 1)
    step = max(1, _BATCH // k)
    for start in range(0, len(xyz), step):
        rows = np.arange(start, min(start + step, len(xyz)))
        _, indices = tree.query(xyz[rows], k=k + 1)
        # Duplicate coordinates can put the centre anywhere among the ties.
        near = np.where(indices[:, :-1] == rows[:, None], indices[:, -1:], indices[:, :-1])
        dx = minimum_image(xyz[near] - xyz[rows, None], box)
        dv = fields[near] - fields[rows, None]
        # Reject degenerate fits rather than interpreting missing directions
        # as zero derivatives. A stacked thin SVD avoids normal equations.
        u, s, vh = np.linalg.svd(dx, full_matrices=False)
        good = s[:, -1] > 1e-12 * s[:, 0]
        grad[rows[good]] = (dv[good].transpose(0, 2, 1) @ u[good] / s[good, None, :]) @ vh[good]
    return grad


@PropertyBase.dataclass
class Turbulence(PropertyBase[dict[str, SimArray]]):
    """Measure Mach number and decompose the local three-dimensional velocity gradient.

    Parameters
    ----------
    neighbours : int, default 32
        Maximum number of other particles per fit.
    sound_speed_field : str, keyword-only, default cs
        Gas sound speed field convertible to km/s.
    box_size : length, keyword-only, optional
        Periodic cube side in position units. Omit for open boundaries.

    Returns
    -------
    dict
        ``.run(sim).value`` contains velocity_gradient, divergence, vorticity and
        shear in km/s/kpc, and optionally dimensionless mach per row.

    See Also
    --------
    FieldGradients : Fit derivatives for other gas fields.

    Notes
    -----
    Use the current velocity frame for Mach = speed / sound speed. Supply
    positive sound speeds in sound_speed_field, or pass None to omit Mach.
    Subtract bulk motion and select the fluid of interest before measuring.
    This calculator does not derive gas temperatures or sound speeds.

    Each fit uses unweighted velocity differences to up to neighbours other
    selected particles. box_size enables a periodic cubic box, in position
    units for numeric input. velocity_gradient[:, i, j] is d v_i / d x_j,
    divergence is the trace, vorticity is the curl and shear is the symmetric
    trace-free strain tensor. Derivatives are NaN for unresolved directions
    (smallest singular value at most 1e-12 times the largest, or fewer than
    three neighbours). All arrays follow the input particle order.

    Examples
    --------
    For gas moving at 2 km/s with cs of 1 km/s, check the Mach number.

    >>> from pynbodyext.properties import Turbulence
    >>> import numpy as np
    >>> out = Turbulence()(gas)
    >>> assert np.allclose(out["mach"], 2)
    """

    signature_name = "pynbodyext.properties.Turbulence"

    neighbours: int = 32
    sound_speed_field: str | None = Param.static(default="cs", kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.neighbours, "neighbours", minimum=3)
        field = self.sound_speed_field
        if field is not None and (not isinstance(field, str) or not field.strip()):
            raise ValueError("sound_speed_field must be a nonempty field name or None.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Decompose the velocity gradient into divergence, vorticity and shear and optionally compute Mach numbers."""
        xyz, scale = coordinates(sim, params.box_size)
        vel = _physical(sim, "vel", "km s^-1")
        grad = _gradients(xyz, vel, params.neighbours, params.box_size) / scale
        result = _velocity_terms(grad)
        if params.sound_speed_field is not None:
            speed = gas_scalar(sim, params.sound_speed_field, "km s^-1", positive=True)
            result["mach"] = SimArray(np.linalg.norm(vel, axis=1) / speed, "1")
        return result


def _velocity_terms(grad: np.ndarray) -> dict[str, SimArray]:
    divergence = np.trace(grad, axis1=1, axis2=2)
    shear = (grad + grad.transpose(0, 2, 1)) / 2 - (divergence / 3)[:, None, None] * np.eye(3)
    curl = grad[:, [2, 0, 1], [1, 2, 0]] - grad[:, [1, 2, 0], [2, 0, 1]]
    return {
        "velocity_gradient": SimArray(grad, _GRADIENT_UNITS),
        "divergence": SimArray(divergence, _GRADIENT_UNITS),
        "vorticity": SimArray(curl, _GRADIENT_UNITS),
        "shear": SimArray(shear, _GRADIENT_UNITS),
    }


@PropertyBase.dataclass
class FieldGradients(PropertyBase[dict[str, SimArray]]):
    """Fit scalar and vector gradients in the selected physical frame.

    Parameters
    ----------
    fields : mapping
        Scalar or vector field names mapped to physical target units.
    neighbours : int, default 32
        Maximum number of other particles per fit.
    box_size : length, keyword-only, optional
        Periodic cube side in position units. Omit for open boundaries.

    Returns
    -------
    dict
        ``.run(sim).value`` maps each input name to derivatives per kpc, with shape
        (N, 3) or (N, components, 3).

    See Also
    --------
    Turbulence : Decompose the velocity gradient.

    Notes
    -----
    Map supplied field names to physical units. The last output axis
    differentiates with respect to x, y and z in kpc. Neighbour selection,
    cubic periodicity and rank checks follow Turbulence.

    Examples
    --------
    Use gas at six points spanning three dimensions, all at the same temperature.

    >>> from pynbodyext.properties import FieldGradients
    >>> import numpy as np
    >>> grad = FieldGradients({"temp": "K"})(gas)
    >>> assert np.allclose(grad["temp"], 0)
    """

    signature_name = "pynbodyext.properties.FieldGradients"
    fields: Mapping[str, str] = Param.static()
    neighbours: int = 32
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.neighbours, "neighbours", minimum=3)
        if not isinstance(self.fields, Mapping) or not self.fields:
            raise ValueError("Map at least one field name to its physical units.")
        _check_names(*self.fields, *self.fields.values())
        self.fields = dict(self.fields)
        record_init_value(self, "fields", self.fields)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Fit local spatial gradients of scalar or vector fields from nearby particles."""
        xyz, scale = coordinates(sim, params.box_size)
        columns = []
        for name, target in params.fields.items():
            values, _ = _read(sim, name, target)
            if values.ndim not in (1, 2):
                raise ValueError(f"{name} must be a scalar or vector field.")
            columns.append(values)
        gradients = _gradients(xyz, np.column_stack(columns), params.neighbours, params.box_size) / scale
        result = {}
        offset = 0
        for (name, target), values in zip(params.fields.items(), columns, strict=True):
            width = 1 if values.ndim == 1 else values.shape[1]
            block = gradients[:, offset] if values.ndim == 1 else gradients[:, offset : offset + width]
            result[name] = SimArray(block, units.Unit(target) / units.kpc)
            offset += width
        return result


_PRESSURE = "Msol km^2 s^-2 kpc^-3"
_ACCELERATION = "km^2 s^-2 kpc^-1"


@PropertyBase.dataclass
class LocalGasDynamics(PropertyBase[dict[str, Any]]):
    """Measure inviscid vorticity sources and optional local pressure imbalance.

    Parameters
    ----------
    neighbours : int, default 32
        Maximum number of other particles per fit.
    density_field : str, keyword-only, default rho
        Mass density field.
    pressure_field : str, keyword-only, default pressure
        Thermal pressure field in physical units.
    acceleration_field : str, keyword-only, optional
        Three-component gravitational acceleration.
    potential_field : str, keyword-only, optional
        Specific gravitational potential, exclusive with acceleration_field.
    min_acceleration : float, keyword-only, default 0.0
        Minimum gravity magnitude for normalization, in km²/s²/kpc.
    box_size : length, keyword-only, optional
        Periodic cube side in position units. Omit for open boundaries.

    Returns
    -------
    dict
        ``.run(sim).value`` contains local velocity derivatives, enstrophy and
        vorticity source terms per gas row. Gravity inputs add support diagnostics.

    See Also
    --------
    FieldGradients : Estimate gradients of additional fluid variables.

    Notes
    -----
    Select gas with physical density, pressure and velocity. Give either
    a total gravitational acceleration vector or a specific potential
    (g = -grad phi) for the same particles to measure hydrostatic support.
    The source of gravity should include all relevant gravitating families.
    hse_residual is grad P - rho g. Its norm divided by |rho g| is hse_error.
    This measures the imbalance of the supplied pressure alone.

    compression, stretching and baroclinic are contributions to the
    material derivative of curl v, without magnetic or viscous terms.
    enstrophy is half the squared curl. Unresolved gradients and relative
    errors at or below min_acceleration (bare km²/s²/kpc) are missing.
    Neighbour geometry follows Turbulence.

    Examples
    --------
    Use gas with uniform pressure p and density rho at the six ends of three orthogonal
    axes.

    >>> from pynbodyext.properties import LocalGasDynamics
    >>> import numpy as np
    >>> out = LocalGasDynamics(pressure_field="p")(gas)
    >>> assert np.allclose(out["baroclinic"], 0)
    """

    signature_name = "pynbodyext.properties.LocalGasDynamics"
    neighbours: int = 32
    density_field: str = Param.static(default="rho", kw_only=True)
    pressure_field: str = Param.static(default="pressure", kw_only=True)
    acceleration_field: str | None = Param.static(default=None, kw_only=True)
    potential_field: str | None = Param.static(default=None, kw_only=True)
    min_acceleration: Param[Any] = Param(default=0.0, target_units=_ACCELERATION, kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)

    def __post_init__(self) -> None:
        check_integer(self.neighbours, "neighbours", minimum=3)
        if self.acceleration_field is not None and self.potential_field is not None:
            raise ValueError("Choose only one acceleration or potential field.")
        _check_names(self.density_field, self.pressure_field)
        for name in (self.acceleration_field, self.potential_field):
            if name is not None:
                _check_names(name)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Estimate local sources of vorticity and optionally compare pressure forces with acceleration."""
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring local fluid dynamics.")
        floor = np.asarray(params.min_acceleration)
        if floor.ndim or floor.dtype.kind not in "iuf" or not 0 <= float(floor) < np.inf:
            raise ValueError("min_acceleration must be a finite nonnegative scalar.")
        if floor and params.acceleration_field is None and params.potential_field is None:
            raise ValueError("Supply gravity to use min_acceleration.")
        xyz, scale = coordinates(sim, params.box_size)
        density = gas_scalar(sim, params.density_field, "Msol kpc^-3", positive=True)
        pressure = gas_scalar(sim, params.pressure_field, _PRESSURE)
        fields = [_physical(sim, "vel", "km s^-1"), density, pressure]
        if params.potential_field is not None:
            fields.append(gas_scalar(sim, params.potential_field, "km^2 s^-2", signed=True))
        grad = _gradients(xyz, np.column_stack(fields), params.neighbours, params.box_size) / scale
        dv, drho, dp = grad[:, :3], grad[:, 3], grad[:, 4]
        valid = np.isfinite(grad).all(axis=(1, 2))
        result: dict[str, Any] = _velocity_terms(dv)
        omega = np.asarray(result["vorticity"])
        compression = -np.asarray(result["divergence"])[:, None] * omega
        stretching = np.einsum("ijk,ik->ij", dv, omega)
        baroclinic = np.cross(drho, dp) / density[:, None] ** 2
        source = compression + stretching + baroclinic
        frequency = units.Unit(_GRADIENT_UNITS)
        force_unit = units.Unit(_PRESSURE) / units.kpc
        result.update(
            gradient_valid=valid,
            density_gradient=SimArray(drho, "Msol kpc^-4"),
            pressure_gradient=SimArray(dp, force_unit),
            compression=SimArray(compression, frequency**2),
            stretching=SimArray(stretching, frequency**2),
            baroclinic=SimArray(baroclinic, frequency**2),
            vorticity_source=SimArray(source, frequency**2),
            enstrophy=SimArray(0.5 * np.sum(omega**2, axis=1), frequency**2),
            enstrophy_source=SimArray(np.sum(omega * source, axis=1), frequency**3),
        )
        if params.acceleration_field is not None:
            gravity, _ = _read(sim, params.acceleration_field, _ACCELERATION)
            if gravity.shape != xyz.shape:
                raise ValueError("Supply one gravitational acceleration three-vector per particle.")
        elif params.potential_field is not None:
            gravity = -grad[:, 5]
        else:
            return result
        force = density[:, None] * gravity
        residual = dp - force
        norm = np.linalg.norm(force, axis=1)
        supported = valid & (norm > 0) & (np.linalg.norm(gravity, axis=1) > floor)
        error = np.divide(np.linalg.norm(residual, axis=1), norm, where=supported, out=np.full_like(norm, np.nan))
        result.update(
            gravity=SimArray(gravity, _ACCELERATION),
            hse_residual=SimArray(residual, force_unit),
            hse_error=SimArray(error, "1"),
            support_valid=supported,
        )
        return result


def _scipy_pairs(
    xyz: np.ndarray, box: float | None, radius: float
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield unique pairs in batches of neighbouring points, at least one query at a time."""
    tree = cKDTree(xyz, boxsize=box)
    counts = tree.query_ball_point(xyz, radius, return_length=True)
    ends = np.cumsum(counts)
    start = 0
    while start < len(xyz):
        budget = int(ends[start] - counts[start]) + _BATCH
        stop = max(start + 1, int(np.searchsorted(ends, budget, side="right")))
        left = np.repeat(np.arange(start, stop), counts[start:stop])
        right = np.concatenate(tree.query_ball_point(xyz[start:stop], radius))
        unique = left < right
        if unique.any():
            i, j = left[unique], right[unique]
            yield i, j, minimum_image(xyz[j] - xyz[i], box)
        start = stop


def _pairs(xyz: np.ndarray, box: float | None, radius: float) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Stream each unordered pair once. Borrowed blocks expire on the next iteration."""
    from pynbody.kdtree import KDTree

    n = len(xyz)
    if n < 2:
        return
    # The upstream tree squares the search radius and can shift coordinates
    # by a box length. Keep the previous path outside its safe numeric range.
    scale = max(radius, float(box)) if box is not None else radius
    limits = np.finfo(float)
    if radius < np.sqrt(limits.tiny) or scale > np.sqrt(limits.max) / 2:
        yield from _scipy_pairs(xyz, box, radius)
        return

    # A private tree keeps the snapshot's SPH smoothing and tree intact.
    # Mass is unused. Both constant columns are read-only zero-stride views.
    tree = KDTree(np.require(xyz, requirements=["A"]), np.broadcast_to(1.0, n), boxsize=box, num_threads=1)
    # Round outwards for the search. Moving the centre to a periodic image
    # can shift the separation by a few ulps of the box length.
    support = radius + 16 * limits.eps * scale
    tree.set_array_ref("smooth", np.broadcast_to(support / 2, n))
    blocksize = min(_BATCH, n * (n - 1) // 2)
    for i, j, dr, _ in tree.pair_blocks(mode="symmetric", blocksize=blocksize, num_threads=1, reuse_buffer=True):
        # Preserve the displacement-first rounding and half-box tie rule.
        yield i, j, dr if box is None else minimum_image(xyz[j] - xyz[i], box)


@PropertyBase.dataclass
class VelocityStructureFunction(PropertyBase[dict[str, np.ndarray]]):
    """Measure absolute velocity increments by physical separation.

    Parameters
    ----------
    separation_edges : sequence or calculator
        Increasing pair separation limits in position units or with explicit units.
    order : int, keyword-only, default 2
        Positive integer moment order.
    box_size : length, keyword-only, optional
        Periodic cube side in position units. Omit for open boundaries.

    Returns
    -------
    dict
        ``.run(sim).value`` contains pair counts and total, longitudinal and
        transverse moments in (km/s)^order per separation bin.

    See Also
    --------
    Turbulence : Fit local velocity derivatives.

    Notes
    -----
    Each distinct unordered particle pair with nonzero separation contributes
    once. separation_edges define half-open bins in position units or with
    explicit lengths. box_size selects minimum-image separations in a cubic
    periodic box. All pairs in range are measured, so using a radius as large
    as the full selection can take quadratic time.

    For each bin, return count and unweighted means of the absolute velocity
    difference raised to a positive integer order. total uses the vector
    norm, longitudinal uses its component along the pair and transverse uses
    the norm of the perpendicular vector. At order 2, total equals the sum
    of the two projections. Empty bins return NaN for all three moments.

    Examples
    --------
    Six distinct gas particles at radius 1 kpc make fifteen unique pairs within 3 kpc.

    >>> from pynbodyext.properties import VelocityStructureFunction
    >>> out = VelocityStructureFunction(["0 kpc", "3 kpc"])(gas)
    >>> assert out["count"][0] == 15
    """

    signature_name = "pynbodyext.properties.VelocityStructureFunction"

    separation_edges: Param[Any] = Param(field_name="pos")
    order: int = Param.static(default=2, kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "separation_edges")
        check_integer(self.order, "order")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve pair separation bin edges in the current position units."""
        return resolve_shell_params(runtime, super().resolve_params(runtime), "separation_edges")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        """Accumulate total, longitudinal and transverse velocity increment moments by pair separation."""
        edges = _boundaries(params.separation_edges, "separation_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("separation_edges must contain at least two nonnegative lengths.")
        axis = BinAxis("separation", "separation", edges[:-1], edges[1:], include_rightmost=False)
        xyz, scale = coordinates(sim, params.box_size)
        vel = _physical(sim, "vel", "km s^-1", readonly=True)
        count = np.zeros(len(edges) - 1, dtype=np.int64)
        sums = {key: np.zeros(len(count)) for key in ("total", "longitudinal", "transverse")}
        for left, right, dr in _pairs(xyz, params.box_size, edges[-1]):
            lag = np.linalg.norm(dr, axis=1)
            bins, _ = axis.assign(lag)
            keep = (lag > 0) & (bins >= 0)
            selected = slice(None) if keep.all() else keep
            index = bins[selected]
            direction = dr[selected] / lag[selected, None]
            dv = vel[right[selected]] - vel[left[selected]]
            along = np.einsum("ij,ij->i", dv, direction)
            increments = {
                "total": np.linalg.norm(dv, axis=1),
                "longitudinal": np.abs(along),
                "transverse": np.linalg.norm(dv - along[:, None] * direction, axis=1),
            }
            count += np.bincount(index, minlength=len(count))
            for key, values in increments.items():
                sums[key] += np.bincount(index, values**params.order, minlength=len(count))
        result: dict[str, np.ndarray] = {"separation_edges": SimArray(edges * scale, "kpc"), "count": count}
        moment_units = units.Unit("km s^-1") ** int(params.order)
        for name, totals in sums.items():
            mean = np.divide(totals, count, where=count > 0, out=np.full_like(totals, np.nan))
            result[name] = SimArray(mean, moment_units)
        return result
