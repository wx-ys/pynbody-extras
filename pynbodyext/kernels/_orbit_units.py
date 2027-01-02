"""Private orbit backend selection and the original unit imports for existing kernels."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from pynbodyext.kernels.orbit_units import (
    ACCELERATION as ACCELERATION,
    ENERGY as ENERGY,
    FREQUENCY as FREQUENCY,
    GRAVITY as GRAVITY,
    KPC_PER_MYR as KPC_PER_MYR,
    MOMENTUM as MOMENTUM,
    SPEED as SPEED,
    TIME as TIME,
    Field as Field,
    physical as physical,
    vectors as vectors,
)
from pynbodyext.util.deps import _native_symbol, native_import_error


@dataclass(frozen=True, slots=True)
class ResolvedField:
    """A selected evaluator and the implementations of its components in summation order."""

    evaluate: Field
    component_backends: tuple[str, ...]

    def __call__(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.evaluate(points)


def operation(name: str, backend: str) -> Any:
    """Choose numerical acceleration once per compiled component."""
    if backend not in ("auto", "native", "numpy"):
        raise ValueError("backend must be auto, native or numpy.")
    if backend == "numpy":
        return None
    result = _native_symbol(name)
    if result is None and backend == "native":
        raise ImportError(f"Rebuild the native extension for {name}.") from native_import_error()
    return result
