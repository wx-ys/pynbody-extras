"""Enclosed masses at specified radii in a particle sample."""

import numpy as np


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
