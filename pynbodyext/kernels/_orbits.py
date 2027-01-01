"""Fixed and adaptive integration of test particles in static and rigidly rotating fields."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels._orbit_units import (
    ACCELERATION,
    ENERGY,
    FREQUENCY,
    KPC_PER_MYR,
    SPEED,
    TIME,
    Field,
    physical,
    vectors,
)
from pynbodyext.kernels.field_diagnostics import inside_sample
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import scalar_in_units

_Force = Callable[[float, np.ndarray], tuple[np.ndarray, np.ndarray]]
_Record = Callable[[int, np.ndarray, np.ndarray, np.ndarray], None]
_W = 1.0 / (2.0 - 2.0 ** (1 / 3))
_STAGES = {"leapfrog": (1.0,), "yoshida4": (_W, 1.0 - 2 * _W, _W)}


def settings(
    dt: Any, steps: int, stride: int, method: str, pattern_speed: Any, phase: Any, start: Any
) -> tuple[float, int, int, float, float, float]:
    """Normalize a signed physical clock, rotation and sampling configuration."""
    delta = scalar_in_units(dt, TIME, "dt")
    count, skip = as_integer(steps, "steps"), as_integer(stride, "stride")
    if delta == 0 or not np.isfinite(count * delta) or count % skip:
        raise ValueError("Use nonzero dt and a stride that divides steps exactly.")
    if method not in _STAGES and method != "dop853":
        raise ValueError("method must be leapfrog, yoshida4 or dop853.")
    omega = scalar_in_units(pattern_speed, FREQUENCY, "pattern_speed")
    angle = scalar_in_units(phase, "rad", "phase")
    epoch = scalar_in_units(start, TIME, "start")
    if not np.isfinite(epoch + count * delta) or epoch + delta == epoch:
        raise ValueError("The requested clock cannot resolve dt.")
    return delta, count, skip, omega, angle, epoch


def tolerances(method: str, rtol: float | None, atol: float | None) -> tuple[float, float] | None:
    """Keep adaptive tolerances explicit and reject unused options."""
    if method != "dop853":
        if rtol is not None or atol is not None:
            raise ValueError("rtol and atol apply only to dop853.")
        return None
    relative = 1.0e-9 if rtol is None else scalar_in_units(rtol, None, "rtol")
    absolute = 1.0e-11 if atol is None else scalar_in_units(atol, None, "atol")
    if relative < 100 * np.finfo(float).eps or absolute <= 0:
        raise ValueError("Require rtol >= 100 machine epsilons and positive atol.")
    return relative, absolute


def initial(position: Any, velocity: Any, *, allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """One input vector and one row give the same ensemble shape."""
    context: dict[str, float] = {}
    q = np.atleast_2d(vectors(position, "kpc", "position", context))
    v = np.atleast_2d(vectors(velocity, SPEED, "velocity", context))
    if q.ndim != 2 or q.shape != v.shape or (not len(q) and not allow_empty):
        raise ValueError("Supply nonempty matching position and velocity of shape (3,) or (N, 3).")
    return q.copy(), v.copy()


def rotate(x: np.ndarray, angle: Any) -> np.ndarray:
    """Rotate each Cartesian vector counterclockwise around z."""
    c, s = np.cos(angle), np.sin(angle)
    out = np.empty_like(x)
    out[..., 0] = c * x[..., 0] - s * x[..., 1]
    out[..., 1] = s * x[..., 0] + c * x[..., 1]
    out[..., 2] = x[..., 2]
    return out


def rotating_frame(
    position: np.ndarray, velocity: np.ndarray, time: np.ndarray, omega: float, angle: float
) -> tuple[SimArray, SimArray]:
    """Transform both positions and time derivatives into the moving axes."""
    phase = -(angle + omega * KPC_PER_MYR * time[:, None])
    relative = velocity.copy()
    relative[..., 0] += omega * position[..., 1]
    relative[..., 1] -= omega * position[..., 0]
    return SimArray(rotate(position, phase), "kpc"), SimArray(rotate(relative, phase), SPEED)


def external_field(callback: Callable[[np.ndarray], tuple[Any, Any]]) -> Field:
    """Check shape and physical units of user-supplied batches before any arithmetic."""

    def field(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi, acc = callback(x)
        potential = physical(phi, ENERGY, "potential")
        acceleration = physical(acc, ACCELERATION, "acceleration")
        if potential.shape != (len(x),) or acceleration.shape != x.shape:
            raise ValueError("The field must return potential (N,) and acceleration (N, 3).")
        return potential, acceleration

    return field


def _adaptive(
    evaluate: _Force,
    record: _Record,
    q: np.ndarray,
    v: np.ndarray,
    time: np.ndarray,
    dt: float,
    rtol: float,
    atol: float,
) -> np.ndarray:
    """Retain only one dense interpolant at a time and check every accepted endpoint."""
    from scipy.integrate import DOP853

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        x, speed = state.reshape(2, -1, 3)
        _, force = evaluate(t, x)
        return np.concatenate((speed.ravel(), force.ravel())) * KPC_PER_MYR

    solver = DOP853(rhs, time[0], np.stack((q, v)).ravel(), time[-1], max_step=abs(dt), rtol=rtol, atol=atol)
    accepted = []
    row = 1
    while solver.status == "running":
        message = solver.step()
        if solver.status == "failed":
            raise RuntimeError(f"Adaptive integration failed at {solver.t} Myr: {message}")
        accepted.append(solver.t - solver.t_old)
        while row < len(time) and solver.direction * (time[row] - solver.t) < 0:
            x, speed = solver.dense_output()(time[row]).reshape(2, -1, 3)
            record(row, x, speed, evaluate(time[row], x)[0])
            row += 1
        x, speed = solver.y.reshape(2, -1, 3)
        at_output = row < len(time) and time[row] == solver.t
        record(row if at_output else -1, x, speed, evaluate(solver.t, x)[0])
        if at_output:
            row += 1
    if row != len(time):
        raise RuntimeError("Incomplete adaptive trajectory.")
    return np.asarray(accepted)


def _fixed(
    evaluate: _Force,
    record: _Record,
    q: np.ndarray,
    v: np.ndarray,
    acc: np.ndarray,
    method: str,
    dt: float,
    steps: int,
    stride: int,
    start: float,
) -> None:
    """Reuse shared endpoint kicks. Time advances only during the drifts."""
    stages = _STAGES[method]
    for i in range(1, steps + 1):
        fraction = 0.0
        for j, weight in enumerate(stages):
            h = weight * dt * KPC_PER_MYR
            v += (0.5 * h) * acc
            q += h * v
            fraction += weight
            t = start + dt * (i if j == len(stages) - 1 else (i - 1) + fraction)
            phi, acc = evaluate(t, q)
            v += (0.5 * h) * acc
        record(i // stride if i % stride == 0 else -1, q, v, phi)


def advance(
    field: Field,
    q: np.ndarray,
    v: np.ndarray,
    method: str,
    dt: float,
    steps: int,
    stride: int,
    omega: float,
    angle: float,
    start: float,
    accuracy: tuple[float, float] | None,
    *,
    sample_bounds: tuple[float, float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Share inertial field rotation, sampling and diagnostics across integration schemes."""
    time = start + dt * np.arange(0, steps + 1, stride)
    position = np.empty((len(time), *q.shape))
    velocity = np.empty_like(position)
    energy = np.empty(position.shape[:2])
    jacobi = np.empty_like(energy)
    worst = np.zeros(len(q))

    calls = 0

    def evaluate(t: float, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal calls
        calls += 1
        if not omega and not angle:
            return field(x)
        phase = angle + omega * KPC_PER_MYR * t
        phi, force = field(rotate(x, -phase))
        return phi, rotate(force, phase)

    reference = jacobi[0]
    covered = np.ones(len(q), dtype=bool) if sample_bounds is not None else None

    def record(row: int, x: np.ndarray, speed: np.ndarray, phi: np.ndarray) -> None:
        e = phi + 0.5 * np.einsum("ij,ij->i", speed, speed)
        ej = e - omega * (x[:, 0] * speed[:, 1] - x[:, 1] * speed[:, 0])
        if not np.isfinite(ej).all():
            raise ValueError(f"Non-finite trajectory after {calls} field evaluations.")
        if covered is not None and sample_bounds is not None:
            covered[:] &= inside_sample(x, sample_bounds)
        if row >= 0:
            position[row], velocity[row], energy[row], jacobi[row] = x, speed, e, ej
        np.maximum(worst, np.abs(ej - reference), out=worst)

    phi, acc = evaluate(start, q)
    record(0, q, v, phi)
    extra: dict[str, Any] = {}
    if accuracy is None:
        _fixed(evaluate, record, q, v, acc, method, dt, steps, stride, start)
    else:
        accepted = _adaptive(evaluate, record, q, v, time, dt, *accuracy)
        extra.update(rtol=accuracy[0], atol=accuracy[1], accepted_dt=SimArray(accepted, TIME))
    if covered is not None:
        extra["in_sample_bounds"] = covered
    residual = jacobi - reference
    magnitude = np.abs(reference)
    return dict(
        time=time,
        position=position,
        velocity=velocity,
        energy=energy,
        jacobi=jacobi,
        angular_momentum=np.cross(position, velocity),
        invariant_error=residual,
        relative_error=np.divide(np.abs(residual), magnitude, where=magnitude > 0, out=np.full_like(residual, np.nan)),
        max_relative_error=np.divide(worst, magnitude, where=magnitude > 0, out=np.full_like(worst, np.nan)),
        max_absolute_error=worst,
        force_evaluations=calls,
        **extra,
    )
