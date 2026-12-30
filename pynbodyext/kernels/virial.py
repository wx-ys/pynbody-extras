"""Symmetric moments, observer kinematics and local time derivatives in physical units."""

from typing import Any

import numpy as np
from pynbody import units

from .orbit_units import ACCELERATION, FREQUENCY, SPEED, vectors

INERTIA = "Msol kpc^2"
RATE = "Msol kpc km s^-1"
ENERGY = "Msol km^2 s^-2"
PRESSURE = ENERGY + " kpc^-3"
MAGNETIC_PRESSURE = units.Unit("g cm^-1 s^-2").ratio(PRESSURE) / (4 * np.pi)


def frobenius(tensor: np.ndarray) -> np.ndarray:
    """Norm on the last xyz pair, without squaring extreme dimensional scales."""
    values = np.asarray(tensor)
    return np.hypot.reduce(values.reshape((*values.shape[:-2], 9)), axis=-1)


def symmetric(a: np.ndarray) -> np.ndarray:
    """Take the symmetric part on the last two axes."""
    return 0.5 * (a + a.swapaxes(-1, -2))


def moment(x: np.ndarray, y: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """Accumulate sym Σ m x yᵀ with bounded scratch and no particle tensor array."""
    result = np.zeros((3, 3))
    for start in range(0, len(mass), 32768):
        part = slice(start, start + 32768)
        result += x[part].T @ (mass[part, None] * y[part])
    return symmetric(result)


def centered(x: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a nearby value first, preserving exactly uniform columns."""
    anchor = x[mass.argmax()]
    relative = x - anchor
    delta = mass @ relative / mass.sum()
    relative -= delta
    return relative, anchor + delta


def vector(value: Any, unit: str, name: str, context: dict[str, float] | None = None) -> np.ndarray:
    """Read one finite xyz vector."""
    result = vectors(value, unit, name, context)
    if result.shape != (3,):
        raise ValueError(f"{name} must be a single three-vector.")
    return result.copy()


def observer(
    frame: str,
    frame_velocity: Any,
    frame_acceleration: Any,
    omega: Any,
    omega_dot: Any,
    context: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Require an unambiguous interpretation of the physical input velocities."""
    if frame not in ("com", "inertial", "translating", "rotating"):
        raise ValueError("frame must be com, inertial, translating or rotating.")
    if frame == "com" and frame_velocity is not None:
        raise ValueError("The mass centre determines frame_velocity in the com frame.")
    if frame in ("com", "inertial") and frame_acceleration is not None:
        raise ValueError("Use translating or rotating for an explicit frame_acceleration.")
    if frame == "translating" and frame_acceleration is None:
        raise ValueError("Supply frame_acceleration for an accelerating translation.")
    if frame != "rotating" and (omega is not None or omega_dot is not None):
        raise ValueError("Only the rotating frame accepts omega or omega_dot.")
    if frame == "rotating" and omega is None:
        raise ValueError("Supply omega in physical components for the rotating frame.")

    def read(value: Any, unit: str, name: str) -> np.ndarray:
        return np.zeros(3) if value is None else vector(value, unit, name, context)

    return (
        read(frame_velocity, SPEED, "frame_velocity"),
        read(frame_acceleration, ACCELERATION, "frame_acceleration"),
        read(omega, FREQUENCY, "omega"),
        read(omega_dot, "km^2 s^-2 kpc^-2", "omega_dot"),
    )


def principal_axes(tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ascending values, eigenvector columns and an eigengap mask."""
    values, directions = np.linalg.eigh(tensor)
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(values), axis=-1, keepdims=True)
    distinct = np.diff(values, axis=-1) > tolerance
    resolved = np.ones(values.shape, dtype=bool)
    resolved[..., :-1] &= distinct
    resolved[..., 1:] &= distinct
    return values, directions, resolved


def _weights(dt: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit monomials on a dimensionless local clock to avoid absolute-age cancellation."""
    span = np.max(np.abs(dt))
    matrix = np.vander(dt / span, increasing=True)
    condition = float(np.linalg.cond(matrix))
    if condition > 1 / np.sqrt(np.finfo(float).eps):
        raise np.linalg.LinAlgError("Ill-conditioned time stencil.")
    derivatives = np.eye(len(dt))[:, 1:3] * [1 / span, 2 / span**2]
    return np.linalg.solve(matrix.T, derivatives).T, condition


def differentiate(
    time: np.ndarray, tensors: np.ndarray, valid: np.ndarray, breaks: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Differentiate at interior points on three or five consecutive valid epochs.

    Time and tensors must use consistent numerical units. Breaks precede the
    indicated epoch. Return first and second derivatives, absolute differences
    from the three-point stencil, sample counts and scaled condition numbers.
    A short stencil has no refinement estimate. Gaps are never interpolated.
    """
    derivatives = np.full((2, *tensors.shape), np.nan)
    error = np.full_like(derivatives, np.nan)
    count = np.zeros(len(time), dtype=int)
    condition = np.full(len(time), np.nan)
    for i in range(1, len(time) - 1):
        for radius in (1, 2):
            left, right = i - radius, i + radius + 1
            if left < 0 or right > len(time) or breaks[left + 1 : right].any() or not valid[left:right].all():
                break
            try:
                weights, estimate = _weights(time[left:right] - time[i])
            except np.linalg.LinAlgError:
                break
            delta = tensors[left:right] - tensors[i]
            trial = np.tensordot(weights, delta, axes=1)
            if not np.isfinite(trial).all():
                break
            if radius == 2:
                error[:, i] = np.abs(derivatives[:, i] - trial)
            derivatives[:, i] = trial
            count[i] = len(delta)
            condition[i] = estimate
    return derivatives, error, count, condition
