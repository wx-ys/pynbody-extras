"""Direction checks and stable angular comparisons for three-component vectors."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _direction(value: ArrayLike) -> np.ndarray:
    vector = np.asarray(value)
    if vector.shape != (3,) or vector.dtype.kind not in "iuf":
        raise ValueError("Expected a real three-component vector.")
    vector = np.asarray(vector, dtype=float)
    scale = np.max(np.abs(vector))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("A spin direction requires a finite, nonzero vector.")
    return vector / scale


def _angles(vectors: np.ndarray, reference: np.ndarray) -> np.ndarray:
    # A common scale drops out of atan2. Bound both factors before taking
    # cross and dot products so even very large angular momenta are safe.
    scaled = vectors / np.max(np.abs(vectors), axis=-1, keepdims=True)
    sine = np.hypot.reduce(np.cross(scaled, reference), axis=-1)
    cosine = np.einsum("...i,i->...", scaled, reference)
    return np.degrees(np.arctan2(sine, cosine))


def spin_angle_deg(first: ArrayLike, second: ArrayLike) -> float:
    """Return the angle in degrees between two directed spin vectors.

    Both inputs must be finite, nonzero real vectors of shape (3,) in the
    same coordinate frame. Magnitudes and units may differ. Opposite spins
    give 180 degrees and invalid directions raise ValueError.

    Parameters
    ----------
    first, second : array-like
        Directed angular momenta of two selections, each with three components.

    Returns
    -------
    float
        Unsigned angular separation in [0, 180] degrees.

    Raises
    ------
    ValueError
        A vector is nonfinite, zero or has the wrong shape.

    See Also
    --------
    AngMomVec : Measure the angular momentum of each component.
    SpinProfile : Retain radius-dependent misalignments.

    Notes
    -----
    For unit directions u and v compute atan2(|u × v|, u · v) in degrees.
    Retain the sign of the dot product to distinguish counter-rotation.
    Subtract a common centre and bulk velocity before measuring the spins.

    Examples
    --------
    >>> from pynbodyext.properties import spin_angle_deg
    >>> spin_angle_deg([0, 0, 2], [0, 0, -1])
    180.0
    """
    return float(_angles(_direction(first), _direction(second)))


def angles(momentum: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Directed angles in degrees, leaving cancelled and empty shells undefined."""
    result = np.full(len(momentum), np.nan)
    oriented = np.any(momentum != 0, axis=1)
    result[oriented] = _angles(momentum[oriented], reference)
    return result


def _unit_vector(vector: Any) -> np.ndarray:
    direction = _direction(vector)
    return direction / np.linalg.norm(direction)
