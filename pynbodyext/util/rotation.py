"""Apply a witnessed spatial rotation to named pynbody vectors."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from pynbody.transformation import Rotation


def rotation_fields(sim: Any, fields: frozenset[str]) -> Iterator[Any]:
    """Visit loaded, non-derived vectors once on the target view and its families."""
    keys = set(sim.keys())
    for name in sorted(keys & fields):
        array = sim[name]
        if not array.derived and array.shape[1:] == (3,):
            yield array
    for family in sim.families():
        view = sim[family]
        for name in sorted((set(view.keys()) - keys) & fields):
            array = view[name]
            if not array.derived and array.shape[1:] == (3,):
                yield array


class FieldRotation(Rotation):
    """Keep native stacking, inversion and lazy reads with the same spatial roles."""

    def __init__(self, target: Any, matrix: np.ndarray, fields: frozenset[str], description: str | None = None):
        self.vector_fields = fields
        super().__init__(target, matrix, description=description)

    def _transform(self, matrix: np.ndarray, f: Any = None) -> None:
        for array in rotation_fields(self.sim if f is None else f, self.vector_fields):
            array[:] = np.dot(matrix, array.transpose()).transpose()

    def _apply_to_array(self, array: Any) -> None:
        if array.name in self.vector_fields:
            super()._apply_to_array(array)
