"""Finite SPH chord geometry shared by individual sightlines and camera rays."""

import numpy as np
from pynbody.sph.kernels import CubicSplineKernel


def _integrate(impact: np.ndarray, lo: np.ndarray, hi: np.ndarray, smooth: np.ndarray) -> np.ndarray:
    """Integrate the normalized cubic spline on clipped chords in units of h."""
    kernel = CubicSplineKernel()
    nodes, weights = np.polynomial.legendre.leggauss(20)
    result = np.zeros_like(impact)
    # Split at closest approach and each spline break. A single full-line
    # projected kernel would overcount particles near the ray endpoints.
    for start in range(0, len(impact), 4096):
        chunk = slice(start, start + 4096)
        b, left, right = impact[chunk], lo[chunk], hi[chunk]
        transition = np.sqrt(np.maximum(0, 1 - b**2))
        for bound in (-transition, 0.0, transition, right):
            end = np.clip(bound, left, right)
            half = (end - left) * 0.5
            keep = half > 0
            if np.any(keep):
                x = left[keep, None] + half[keep, None] * (nodes + 1)
                radii = np.hypot(b[keep, None], x)
                result[chunk][keep] += half[keep] * (kernel.value(radii, 1.0) @ weights)
            left = end
    return result / smooth**2


def sph_chords(
    positions: np.ndarray, smooth: np.ndarray, start: np.ndarray, end: np.ndarray, direction: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return hit indices, centre depths, impact parameters and clipped spline integrals.

    Lengths are in kpc and the integrals in kpc^-2. Supply either a single
    directed ray or one ray per candidate. Keep input order so the caller can
    sort the hits within each ray without losing the original particle IDs.
    """
    # Compute both signed offsets directly. Subtracting two large distances
    # can erase a narrow kernel at the far endpoint of a long segment.
    delta = positions - start
    far = positions - end
    distance = np.einsum("...j,...j->...", delta, direction)
    offset = np.einsum("...j,...j->...", far, direction)
    closer = np.abs(offset) < np.abs(distance)
    delta[closer] = far[closer]
    along = np.where(closer, offset, distance)
    impact = np.linalg.norm(delta - along[:, None] * direction, axis=1)
    b = impact / smooth
    extent = np.sqrt(np.maximum(0, 4 - b**2))
    lo = np.maximum(-distance / smooth, -extent)
    hi = np.minimum(-offset / smooth, extent)
    hit = np.flatnonzero(lo < hi)
    kernel = _integrate(b[hit], lo[hit], hi[hit], smooth[hit]) if len(hit) else np.empty(0)
    return hit, distance[hit], impact[hit], kernel
