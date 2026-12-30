"""Data exchanged by prepared gravity solvers and snapshot adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import ArrayLike


@dataclass(frozen=True)
class MeshRefinement:
    """One optional, smoothly weighted cubic refinement for periodic P³M.

    Parameters
    ----------
    centre : array-like
        Centre of the patch in the same chart as the sources.
    width : float
        Side length including the transition region. Leave room for
        an additional coarse cutoff in the parent box.
    mesh : int
        Cells per axis on the finer padded mesh. The fine spacing
        must be smaller than the parent spacing.

    Notes
    -----
    A particle's weight is one in the inner 80 percent of the side
    and tapers to zero at each face. The product of the two weights
    blends the parent and refined pair interactions. Weights are
    frozen for the evaluation of spatial derivatives.

    Examples
    --------
    >>> from pynbodyext.gravity import Gravity, MeshRefinement
    >>> g = Gravity([[0.98, 0.5, 0.5], [0.02, 0.5, 0.5]], [1.0, 2.0])
    >>> patch = MeshRefinement([0, 0.5, 0.5], width=0.2, mesh=40)
    >>> f = g.prepare("p3m", box_size=1, mesh=32, refinement=patch)
    >>> assert f.evaluate().diagnostics["refinement_sources"] == 2
    """

    centre: ArrayLike
    width: float
    mesh: int


@dataclass(frozen=True)
class GravityResult:
    """Gravity observables in target order, with the numerical configuration.

    Unrequested fields are None. The tidal tensor is the acceleration
    Jacobian, with shape (M, 3, 3). The array interface uses G = 1.
    The snapshot adapter returns physical SimArrays.

    Examples
    --------
    >>> from pynbodyext.gravity import Gravity
    >>> result = Gravity([[0, 0, 0]], [2.0]).solve([[1.0, 0.0, 0.0]], method="direct")
    >>> assert result.potential[0] == -2 and result.acceleration[0, 0] == -2
    >>> assert result.tidal is None
    """

    potential: np.ndarray | None
    acceleration: np.ndarray | None
    tidal: np.ndarray | None
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class Targets:
    """A borrowed batch. Only implicit targets represent a full self query."""

    points: np.ndarray
    rows: np.ndarray | None
    lengths: np.ndarray | None
    internal: bool

    def slice(self, start: int, stop: int) -> Targets:
        return Targets(
            self.points[start:stop],
            None if self.rows is None else self.rows[start:stop],
            None if self.lengths is None else self.lengths[start:stop],
            False,
        )
