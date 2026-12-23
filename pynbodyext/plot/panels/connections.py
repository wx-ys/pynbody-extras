"""Join marks across panels using their displayed geometry on each draw."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from matplotlib.patches import Circle, ConnectionPatch, Rectangle
from matplotlib.transforms import IdentityTransform

if TYPE_CHECKING:
    from collections.abc import Mapping

    from matplotlib.axes import Axes
    from matplotlib.patches import Patch

_Mark = Rectangle | Circle


def _project(mark: _Mark) -> tuple[np.ndarray, np.ndarray]:
    """Return the screen centre and linear part of the unit square or disk transform."""
    transform = mark.get_transform()
    matrix = transform.get_matrix()[:2, :2]
    centre = transform.transform((0.5, 0.5) if isinstance(mark, Rectangle) else (0.0, 0.0))
    if (
        not transform.is_affine
        or not np.isfinite(centre).all()
        or not np.isfinite(matrix).all()
        or np.linalg.det(matrix) == 0
        or (isinstance(mark, Circle) and mark.radius <= 0)
    ):
        raise ValueError("Use nondegenerate marks with finite affine display transforms.")
    return centre, matrix


def _facing(matrix: np.ndarray, toward: np.ndarray, across: np.ndarray) -> np.ndarray:
    """Select the most directly facing edge, ordered in a common screen direction."""
    normals = np.linalg.inv(matrix)
    scores = normals @ toward / np.linalg.norm(normals, axis=1)
    axis = int(np.argmax(np.abs(scores)))
    midpoint = np.sign(scores[axis]) * matrix[:, axis] / 2
    offset = matrix[:, 1 - axis] / 2
    if offset @ across < 0:
        offset = -offset
    return np.array([midpoint - offset, midpoint + offset])


def _tangents(delta: np.ndarray, a: np.ndarray, b: np.ndarray, toward: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the common supporting lines even when a circle displays as an ellipse."""
    from scipy.optimize import brentq

    # The support distance of a transformed unit disk along n is |M.T @ n|.
    # A shared line has the same offset from the origin for both disks.
    def difference(angle: float) -> float:
        n = np.array([np.cos(angle), np.sin(angle)])
        return float(delta @ n + np.linalg.norm(n @ b) - np.linalg.norm(n @ a))

    direction = np.arctan2(toward[1], toward[0])
    if difference(direction) <= 0 or difference(direction + np.pi) >= 0:
        raise ValueError("The projected marks need two distinct external tangents.")
    angles = [brentq(difference, direction - np.pi, direction), brentq(difference, direction, direction + np.pi)]
    normals = np.column_stack((np.cos(angles), np.sin(angles)))

    def contacts(matrix: np.ndarray) -> np.ndarray:
        local = normals @ matrix
        return (local / np.linalg.norm(local, axis=1, keepdims=True)) @ matrix.T

    return contacts(a), contacts(b)


def _endpoints(first: _Mark, second: _Mark) -> np.ndarray:
    start, a = _project(first)
    end, b = _project(second)
    delta = end - start
    if not delta.any():
        raise ValueError("The projected marks need distinct centres.")
    # Aim across the gap. Offset marks can overlap along one axis even
    # when their centres are farther apart along that axis.
    if isinstance(first, Circle):
        reach = np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)
    else:
        reach = (np.abs(a) + np.abs(b)).sum(axis=1) / 2
    gap = np.sign(delta) * np.maximum(np.abs(delta) - reach, 0)
    toward = gap if gap.any() else delta
    if isinstance(first, Circle):
        left, right = _tangents(delta, a, b, toward)
    else:
        across = np.array([-toward[1], toward[0]])
        left, right = _facing(a, toward, across), _facing(b, -toward, across)
    return np.stack((start + left, end + right), axis=1)


class _Connection(ConnectionPatch):
    """Resolve endpoints after layout, including the final pass of a tight export."""

    def __init__(self, first: _Mark, second: _Mark, side: int, points: np.ndarray, **kwargs: Any) -> None:
        self._first, self._second, self._side = first, second, side
        super().__init__(
            tuple(points[0]),
            tuple(points[1]),
            IdentityTransform(),
            axesA=cast("Axes", first.axes),
            axesB=cast("Axes", second.axes),
            **kwargs,
        )
        self.set_in_layout(False)

    def draw(self, renderer: Any) -> None:
        if self._first.axes is not self.axesA or self._second.axes is not self.axesB:
            return
        try:
            start, end = _endpoints(self._first, self._second)[self._side]
        except ValueError:
            # A zoom may temporarily put one mark inside the other.
            return
        self.xy1, self.xy2 = tuple(start), tuple(end)
        super().draw(renderer)


def connect(
    axes: Mapping[str, Axes], first: Patch, second: Patch, *, mode: str | None = None, **kwargs: Any
) -> tuple[ConnectionPatch, ConnectionPatch]:
    """Attach two removable connections between rectangles or circles on different panels."""
    if isinstance(first, Rectangle) and isinstance(second, Rectangle):
        expected = "corners"
    elif isinstance(first, Circle) and isinstance(second, Circle):
        expected = "tangent"
    else:
        raise ValueError("Connect two rectangles or two circles.")
    if mode is not None and mode != expected:
        raise ValueError(f"Use mode={expected!r} for these marks.")
    a, b = first.axes, second.axes
    if (
        a is None
        or b is None
        or a is b
        or a not in axes.values()
        or b not in axes.values()
        or a.figure is None
        or a.figure is not b.figure
    ):
        raise ValueError("Use marks from two different panels in this grid.")
    points = _endpoints(first, second)
    links = _Connection(first, second, 0, points[0], **kwargs), _Connection(first, second, 1, points[1], **kwargs)
    for link in links:
        a.figure.add_artist(link)
    return links
