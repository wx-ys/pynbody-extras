"""Directional radial transport and weighted wind speeds."""

from typing import Any

import numpy as np

from pynbodyext.calculate.bins._measurements._spin import _direction


def _unit_vector(vector: Any) -> np.ndarray:
    direction = _direction(vector)
    return direction / np.linalg.norm(direction)
