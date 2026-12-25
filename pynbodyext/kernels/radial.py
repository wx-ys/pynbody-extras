"""Physical shell radii and enclosed masses in a particle sample."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.util._particle_fields import gas_scalar

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap


def shell_radii(sim: SimSnap) -> np.ndarray:
    """Use the exact r field that determines shell membership, in position units."""
    if not len(sim):
        return np.empty(0)
    pos = sim["pos"]
    radial = sim["r"]
    radius = gas_scalar(sim, radial, pos.units, role="Radial positions")
    # Recomputing a float32 norm in float64 can move a boundary particle
    # into a different shell. Use the norm only to reject unrelated r fields.
    precision = float(np.finfo(float).eps)
    for array in (pos, radial):
        if array.dtype.kind == "f":
            precision = max(precision, float(np.finfo(array.dtype).eps))
    expected = np.linalg.norm(np.asarray(pos, dtype=float), axis=1)
    if not np.allclose(radius, expected, rtol=4 * precision, atol=0):
        raise ValueError("Spherical shells require r to match the distance computed from particle positions.")
    return radius


def _enclosed(radius: np.ndarray, mass: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Mass strictly inside each radius, including matter below the first shell."""
    # Sort the small set of apertures instead of the particle catalogue.
    unique, index = np.unique(limits.ravel(), return_inverse=True)
    groups = np.searchsorted(unique, radius, side="right")
    cumulative = np.bincount(groups, weights=mass, minlength=unique.size).astype(float, copy=False).cumsum()
    return cumulative[index].reshape(limits.shape)
