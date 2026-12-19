"""Local particle velocity gradients and two-point velocity statistics."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap
from scipy.spatial import cKDTree

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase

from ._gas import _boundaries, freeze_axis, gas_scalar, resolve_shell_params
from ._neighbourhood import check_integer, coordinates, minimum_image
from .binding import _physical

__all__ = ["Turbulence", "VelocityStructureFunction"]

# Bound the temporary arrays for the local fits and for exact pair enumeration.
_BATCH = 65536
_GRADIENT_UNITS = "km s^-1 kpc^-1"


def _gradients(xyz: np.ndarray, vel: np.ndarray, neighbours: int, box: float | None) -> np.ndarray:
    """Solve delta_v = gradient @ delta_x, separately at each particle."""
    grad = np.full((len(xyz), 3, 3), np.nan)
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
        dv = vel[near] - vel[rows, None]
        # Reject degenerate fits rather than interpreting missing directions
        # as zero derivatives. A stacked thin SVD avoids normal equations.
        u, s, vh = np.linalg.svd(dx, full_matrices=False)
        good = s[:, -1] > 1e-12 * s[:, 0]
        grad[rows[good]] = (dv[good].transpose(0, 2, 1) @ u[good] / s[good, None, :]) @ vh[good]
    return grad


@PropertyBase.dataclass
class Turbulence(PropertyBase[dict[str, SimArray]]):
    """Measure Mach number and decompose the local three-dimensional velocity gradient.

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
        xyz, scale = coordinates(sim, params.box_size)
        vel = _physical(sim, "vel", "km s^-1")
        grad = _gradients(xyz, vel, params.neighbours, params.box_size) / scale
        divergence = np.trace(grad, axis1=1, axis2=2)
        shear = (grad + grad.transpose(0, 2, 1)) / 2 - (divergence / 3)[:, None, None] * np.eye(3)
        curl = grad[:, [2, 0, 1], [1, 2, 0]] - grad[:, [1, 2, 0], [2, 0, 1]]
        result = {
            "velocity_gradient": SimArray(grad, _GRADIENT_UNITS),
            "divergence": SimArray(divergence, _GRADIENT_UNITS),
            "vorticity": SimArray(curl, _GRADIENT_UNITS),
            "shear": SimArray(shear, _GRADIENT_UNITS),
        }
        if params.sound_speed_field is not None:
            speed = gas_scalar(sim, params.sound_speed_field, "km s^-1", positive=True)
            result["mach"] = SimArray(np.linalg.norm(vel, axis=1) / speed, "1")
        return result


def _pairs(xyz: np.ndarray, box: float | None, radius: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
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
            yield left[unique], right[unique]
        start = stop


@PropertyBase.dataclass
class VelocityStructureFunction(PropertyBase[dict[str, np.ndarray]]):
    """Measure absolute velocity increments by physical separation.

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
    """

    signature_name = "pynbodyext.properties.VelocityStructureFunction"

    separation_edges: Param[Any] = Param(field_name="pos")
    order: int = Param.static(default=2, kw_only=True)
    box_size: Param[Any] = Param(default=None, field_name="pos", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "separation_edges")
        check_integer(self.order, "order")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime), "separation_edges")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, np.ndarray]:
        edges = _boundaries(params.separation_edges, "separation_edges")
        if len(edges) < 2 or edges[0] < 0:
            raise ValueError("separation_edges must contain at least two nonnegative lengths.")
        axis = BinAxis("separation", "separation", edges[:-1], edges[1:], include_rightmost=False)
        xyz, scale = coordinates(sim, params.box_size)
        vel = _physical(sim, "vel", "km s^-1")
        count = np.zeros(len(edges) - 1, dtype=np.int64)
        sums = {key: np.zeros(len(count)) for key in ("total", "longitudinal", "transverse")}
        for left, right in _pairs(xyz, params.box_size, edges[-1]):
            dr = minimum_image(xyz[right] - xyz[left], params.box_size)
            lag = np.linalg.norm(dr, axis=1)
            bins, _ = axis.assign(lag)
            keep = (lag > 0) & (bins >= 0)
            index = bins[keep]
            direction = dr[keep] / lag[keep, None]
            dv = vel[right[keep]] - vel[left[keep]]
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
