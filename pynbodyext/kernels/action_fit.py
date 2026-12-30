"""Recover a canonical torus from regularly sampled toy coordinates."""

import numpy as np

from pynbodyext.kernels.spherical_actions import Coordinates

REASONS = (
    "valid",
    "nonconservation",
    "singular_toy",
    "undersampled",
    "incomplete_coverage",
    "ill_conditioned",
    "nonphysical_fit",
    "large_residual",
)


def harmonic_toy(p: np.ndarray, v: np.ndarray) -> tuple[Coordinates, np.ndarray]:
    """Set two harmonic scales by the time-averaged virial ratios of each trajectory."""
    radial = (p[:, :, :2] ** 2).sum(axis=2)
    speed = (v[:, :, :2] ** 2).sum(axis=2)
    z, vz = p[:, :, 2], v[:, :, 2]
    lz = p[:, :, 0] * v[:, :, 1] - p[:, :, 1] * v[:, :, 0]
    sign = np.sign(lz)
    with np.errstate(invalid="ignore", divide="ignore"):
        om = np.sqrt(speed.mean(axis=0) / radial.mean(axis=0))
        nu = np.sqrt((vz * vz).sum(axis=0) / (z * z).sum(axis=0))
        radial_action = ((speed + om**2 * radial) / (2 * om) - np.abs(lz)) / 2
        vertical_action = (vz**2 + nu**2 * z**2) / (2 * nu)
        wr = np.arctan2(2 * om * (p[:, :, :2] * v[:, :, :2]).sum(axis=2), speed - om**2 * radial)
        wp = np.arctan2(om * p[:, :, 1] - sign * v[:, :, 0], om * p[:, :, 0] + sign * v[:, :, 1])
        wz = np.arctan2(nu * z, vz)
    actions = np.stack((radial_action, lz, vertical_action), axis=2)
    angles = np.stack((wr, wp, wz), axis=2)
    frequencies = np.column_stack((2 * om, sign[0] * om, nu))
    return Coordinates(actions, angles, frequencies), np.column_stack((om, nu))


def modes(order: int) -> np.ndarray:
    """Nonredundant meridional harmonics with vertical reflection symmetry."""
    return np.asarray(
        [
            (r, z)
            for r in range(order + 1)
            for z in range(-order, order + 1)
            if (r > 0 or z > 0) and not z % 2 and r + abs(z) <= order
        ],
        dtype=int,
    )


def _solve(design: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Scale columns and use the singular spectrum without squaring the condition number."""
    norm = np.linalg.norm(design, axis=0)
    norm[norm == 0] = 1
    solution, _, rank, singular = np.linalg.lstsq(design / norm, targets, rcond=None)
    condition = singular[0] / singular[-1] if rank == len(norm) else np.inf
    weights = solution / norm[:, None]
    rms = np.sqrt(np.mean((design @ weights - targets) ** 2))
    return weights, float(condition), float(rms)


def _recover(
    actions: np.ndarray, theta: np.ndarray, time: np.ndarray, harmonics: np.ndarray, phase: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """One cosine system for both oscillation actions and a sine system for three phases."""
    count = len(time)
    cos = np.cos(phase)
    one = np.ones(count)
    design = np.vstack(
        [np.column_stack((one, 0 * one, cos * harmonics[:, 0])), np.column_stack((0 * one, one, cos * harmonics[:, 1]))]
    )
    fit, condition, amplitude = _solve(design, actions[:, [0, 2]].T.reshape(-1, 1))
    span = time[-1] - time[0]
    linear = np.column_stack((one, (time - time[0]) / span, np.sin(phase)))
    angles, cond, residual = _solve(linear, theta)
    j = np.array([fit[0, 0], np.mean(actions[:, 1]), fit[1, 0]])
    return (
        j,
        angles[0] % (2 * np.pi),
        angles[1] / span,
        fit[2:, 0],
        -angles[2:],
        max(condition, cond),
        amplitude,
        residual,
    )


def recover(
    toy: Coordinates,
    time: np.ndarray,
    harmonics: np.ndarray,
    drift: np.ndarray,
    min_cycles: float,
    max_drift: float,
    max_residual: float,
) -> dict[str, np.ndarray]:
    """Reject underdetermined trajectories before reporting any fitted constants."""
    n = toy.actions.shape[1]
    j, w, omega = np.full((3, n, 3), np.nan)
    coefficients = np.full((n, len(harmonics)), np.nan)
    derivatives = np.full((n, len(harmonics), 3), np.nan)
    condition, amplitude, residual = np.full((3, n), np.nan)
    cycles, step = np.full((2, n, len(harmonics)), np.nan)
    # An exact whole turn between outputs is invisible to phase unwrapping.
    # Compare the nominal toy periods with the output spacing independently.
    rates = np.abs(toy.frequencies)
    peak = rates.max(axis=0) if rates.ndim == 3 else rates
    advance = peak * np.max(np.abs(np.diff(time)))
    reason = np.zeros(n, dtype=np.int8)
    reason[drift > max_drift] = 1
    for i in np.flatnonzero(reason == 0):
        data = toy.actions[:, i]
        angles = toy.angles[:, i]
        if (
            not np.isfinite(data).all()
            or not np.isfinite(angles).all()
            or not np.isfinite(advance[i]).all()
            or np.any(np.abs(data) < 1e-12 * np.sum(np.abs(data), axis=1)[:, None])
        ):
            reason[i] = 2
            continue
        theta = np.unwrap(angles, axis=0)
        phase = theta[:, [0, 2]] @ harmonics.T
        cycles[i] = np.ptp(phase, axis=0) / (2 * np.pi)
        step[i] = np.max(np.abs(np.diff(phase, axis=0)), axis=0)
        if max(np.max(step[i]), np.max(advance[i]), np.max(np.abs(np.diff(theta, axis=0)))) >= np.pi:
            reason[i] = 3
            continue
        if np.min(cycles[i]) < min_cycles:
            reason[i] = 4
            continue
        (j[i], w[i], omega[i], coefficients[i], derivatives[i], condition[i], amplitude[i], residual[i]) = _recover(
            data, theta, time, harmonics, phase
        )
        if condition[i] > 1e8:
            reason[i] = 5
        elif np.any(j[i, [0, 2]] < 0) or np.any(omega[i, [0, 2]] <= 0) or j[i, 1] * omega[i, 1] <= 0:
            reason[i] = 6
        elif amplitude[i] > max_residual * np.linalg.norm(j[i, [0, 2]]) or residual[i] > max_residual:
            reason[i] = 7
    bad = reason != 0
    for array in (j, w, omega, coefficients, derivatives):
        array[bad] = np.nan
    return {
        "actions": j,
        "angles": w,
        "frequencies": omega,
        "coefficients": coefficients,
        "derivatives": derivatives,
        "condition": condition,
        "action_rms": amplitude,
        "angle_rms": residual,
        "cycles": cycles,
        "max_phase_step": step,
        "toy_phase_step": advance,
        "reason": reason,
        "valid": ~bad,
    }
