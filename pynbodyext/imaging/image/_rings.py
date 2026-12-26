"""Detector coordinates and unit-preserving row access for elliptical profiles."""

from typing import Any

import numpy as np
from pynbody import units


def scalar(values: np.ndarray, index: int) -> Any:
    # Integer indexing strips SimArray units. A zero-dimensional view keeps them.
    if units.has_unit(values):
        return values[index : index + 1].reshape(())
    return values[index].item()


def coordinates(
    x0: float, y0: float, sma: float, q: float, pa: float, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a closed ellipse in a common system with PA in radians."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 4:
        raise ValueError("n must be an integer of at least four, including the closing point.")
    t = np.linspace(0.0, 2 * np.pi, n)
    u, v = np.cos(t), q * np.sin(t)
    v[-1] = 0
    c, s = np.cos(pa), np.sin(pa)
    return x0 + sma * (c * u - s * v), y0 + sma * (s * u + c * v)
