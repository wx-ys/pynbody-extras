"""Public column conventions and unit-aware operations shared by stellar measurements."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody.array import SimArray

from pynbodyext.kernels.vectors import _direction, angles

_NORTH = (0.0, 0.0, 1.0)
_MOMENTUM = tuple(f"spin_angular_momentum_{axis}" for axis in "xyz")


_LOG_FIELDS = {"log_abundance": "abundance_log", "relative_abundance": "abundance_relative"}


def _reference(vector: ArrayLike) -> tuple[float, float, float]:
    x, y, z = _direction(vector)
    return float(x), float(y), float(z)


def _from_components(columns: Any, reference: ArrayLike, **context: float) -> SimArray:
    # A detached profile can contain individually converted display columns.
    vectors = np.column_stack([np.asarray(columns[key].in_units("Msol kpc km s^-1", **context)) for key in _MOMENTUM])
    return SimArray(angles(vectors, _direction(reference)), "deg")
