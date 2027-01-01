"""Radial projections and enclosed masses for particle samples."""

import numpy as np


def radial_projection(
    pos: np.ndarray, vel: np.ndarray, radius: np.ndarray, hubble: float
) -> tuple[np.ndarray, np.ndarray]:
    """Project a finite (N, 3) sample onto its outward radial direction.

    Supply positive geometric radii and a scalar expansion rate in velocity
    per length. Return signed speeds and a mask of unresolved signs. Only
    position precision enters the rounding estimate for the expansion.
    """
    if any(np.ma.is_masked(a) for a in (pos, vel, radius, hubble)):
        raise ValueError("Radial projection requires complete inputs.")
    if radius.ndim != 1 or pos.shape != (len(radius), 3) or vel.shape != pos.shape or np.any(radius <= 0):
        raise ValueError("Supply matching (N, 3) positions and velocities and N positive radii.")
    # Per-term input rounding and a three-term dot product in double precision.
    # An absolute speed floor would also erase a small, well-resolved radial flow.
    u = np.finfo(float).eps / 2
    gamma = 3 * u / (1 - 3 * u)
    position_error = np.finfo(pos.dtype).eps / 2 if pos.dtype.kind == "f" else 0.0
    velocity_error = np.finfo(vel.dtype).eps / 2 if vel.dtype.kind == "f" else 0.0
    dot = np.einsum("ij,ij->i", pos, vel, dtype=float)
    magnitude = np.einsum(
        "ij,ij->i", np.abs(pos.astype(float, copy=False)), np.abs(vel.astype(float, copy=False)), dtype=float
    )
    speed = dot / radius
    bound = (position_error + velocity_error + gamma) * (magnitude / radius)
    if hubble:
        expansion = hubble * radius
        speed += expansion
        bound += (position_error + gamma) * np.abs(expansion)
    uncertain = (bound > 0) & (np.abs(speed) <= bound)
    speed[uncertain] = 0.0
    return speed, uncertain


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)


def validate_annuli(lo: np.ndarray, hi: np.ndarray) -> None:
    """Apply identical radial checks to live geometry and detached profiles."""
    if lo.ndim != 1 or lo.shape != hi.shape or not np.isfinite([lo, hi]).all() or np.any(lo < 0) or np.any(hi <= lo):
        raise ValueError("Require finite nonnegative radii and positive widths.")
    if np.any(lo[1:] < hi[:-1]):
        raise ValueError("Radial bins must be ordered and must not overlap.")
