"""Conservative orbit-family candidates from resolved lines, shape and circulation."""

from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels._orbit_units import FREQUENCY, KPC_PER_MYR
from pynbodyext.kernels.frequencies import _lines


def _geometry(x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    momentum = np.cross(x, v)
    scale = np.linalg.norm(x, axis=2) * np.linalg.norm(v, axis=2)
    momentum[np.abs(momentum) < 1e-12 * scale[..., None]] = 0.0
    total = np.abs(momentum).sum(axis=0)
    circulation = np.divide(momentum.sum(axis=0), total, out=np.zeros_like(total), where=total > 0)
    # Reject a straight line even if individual Cartesian signals are periodic.
    centred = x - x.mean(axis=0)
    shape = np.einsum("tni,tnj->nij", centred, centred)
    axes = np.linalg.eigvalsh(shape)
    extended = axes[:, 1] > 1e-8 * axes[:, 2]
    planar = np.linalg.eigvalsh(shape[:, :2, :2])
    ratio = np.sqrt(
        np.divide(np.maximum(planar[:, 0], 0), planar[:, 1], out=np.full(len(shape), np.nan), where=planar[:, 1] > 0)
    )
    angle = 0.5 * np.arctan2(2 * shape[:, 0, 1], shape[:, 0, 0] - shape[:, 1, 1])
    angle[~(ratio < 1 - 1e-12)] = np.nan
    return circulation, extended, ratio, angle


def _cylindrical_lines(x: np.ndarray, dt: float, options: tuple[int, int, float]) -> tuple[np.ndarray, np.ndarray]:
    radial, azimuthal = np.full((2, x.shape[1]), np.nan)
    factor = 2 * np.pi / (dt * KPC_PER_MYR)
    for i, orbit in enumerate(x.transpose(1, 0, 2)):
        signal = orbit[:, 0] + 1j * orbit[:, 1]
        radius = np.abs(signal)
        if np.ptp(radius) > 1e-12 * np.max(radius):
            radial[i] = _lines(radius, *options)[0][0] * abs(factor)
        azimuthal[i] = _lines(signal, *options)[0][0] * factor
    return radial, azimuthal


def candidates(
    x: np.ndarray,
    v: np.ndarray,
    dt: float,
    speed: float,
    options: tuple[int, int, float],
    omega: np.ndarray,
    changes: np.ndarray,
) -> dict[str, Any]:
    """Return diagnostics even when the criteria do not support a family."""
    circulation, extended, ratio, angle = _geometry(x, v)
    radial, azimuthal = _cylindrical_lines(x, dt, options)
    families = np.full(x.shape[1], "unclassified", dtype="U12")
    axes = np.full(x.shape[1], "", dtype="U1")
    active = np.ptp(x, axis=0) > 1e-10 * np.max(np.abs(x), axis=(0, 2))[:, None]
    stable = extended & (active.sum(axis=1) >= 2) & np.all(~active | (changes <= 0.05), axis=1)
    for i in np.flatnonzero(stable):
        flow = np.abs(circulation[i])
        if np.max(flow) <= 0.3:
            families[i] = "box"
            continue
        axis = int(np.argmax(flow))
        u, w = np.delete(omega[i], axis)
        if flow[axis] < 0.95 or not abs(u - w) <= 0.02 * max(u, w):
            continue
        axes[i] = "xyz"[axis]
        families[i] = "tube"
        if (
            axis == 2
            and speed * circulation[i, 2] > 0
            and speed * azimuthal[i] > 0
            and ratio[i] <= 0.7
            and abs(angle[i]) <= np.pi / 12
            and abs(radial[i] - 2 * abs(azimuthal[i])) <= 0.02 * radial[i]
        ):
            families[i] = "x1-related"
    return {
        "family": families,
        "circulation": circulation,
        "circulation_axis": axes,
        "axis_ratio": ratio,
        "major_axis_angle": SimArray(angle, "rad"),
        "omega_R": SimArray(radial, FREQUENCY),
        "omega_phi": SimArray(azimuthal, FREQUENCY),
    }
