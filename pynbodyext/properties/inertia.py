"""Three-dimensional rotational inertia in the active particle frame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase, PropertyBase

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

__all__ = ["InertiaTensor", "PrincipalAxes"]


@PropertyBase.dataclass
class InertiaTensor(PropertyBase[SimArray]):
    """Measure the classical inertia tensor about the current origin.

    Parameters
    ----------
    mass_field : str, default "mass"
        Field containing one finite, nonnegative mass per particle.

    Returns
    -------
    pynbody.array.SimArray
        Symmetric 3 by 3 tensor in Msol kpc^2. An empty selection gives zero.

    Notes
    -----
    Each particle contributes m (|r|^2 Id - r r^T). Positions must be finite.
    Center and wrap the view explicitly before measuring. Use filters to
    select a family or aperture.

    Examples
    --------
    >>> from pynbodyext.filters import FamilyFilter
    >>> tensor = InertiaTensor().filter(FamilyFilter("star"))
    >>> matrix = tensor(sim)  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.InertiaTensor"

    mass_field: str = "mass"

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        pos, mass = sim["pos"], sim[params.mass_field]
        if mass.shape != (len(sim),):
            raise ValueError("mass_field must contain one mass per particle.")
        xyz, weights = np.asarray(pos), np.asarray(mass)
        if not np.isfinite(xyz).all() or not np.isfinite(weights).all():
            raise ValueError("Positions and masses must be finite.")
        if np.any(weights < 0):
            raise ValueError("mass_field must contain nonnegative masses.")

        context = sim.conversion_context()
        scale = mass.units.ratio("Msol", **context) * pos.units.ratio("kpc", **context) ** 2
        # Accumulate only the 3 by 3 second moments. Summing perpendicular
        # terms directly avoids catastrophic cancellation for elongated systems.
        second = np.einsum("ni,nj,n->ij", xyz, xyz, weights, dtype=float)
        xx, yy, zz = second.diagonal()
        inertia = -second
        np.fill_diagonal(inertia, [yy + zz, xx + zz, xx + yy])
        inertia *= scale
        if not np.isfinite(inertia).all():
            raise ValueError("The inertia tensor must be finite.")
        return SimArray(inertia, "Msol kpc^2")


@PostprocessorBase.dataclass
class PrincipalAxes(PostprocessorBase[tuple[SimArray, np.ndarray]]):
    """Diagonalize a three-dimensional inertia tensor.

    Parameters
    ----------
    source : calculator, keyword-only
        A calculator such as InertiaTensor returning a real symmetric
        3 by 3 SimArray with units of mass times length squared.

    Returns
    -------
    moments : pynbody.array.SimArray
        Ascending principal moments in the source units. Negative moments
        within roundoff of zero are clipped to zero. Larger negative
        moments indicate an invalid inertia tensor and raise ValueError.
    axes : numpy.ndarray
        Right-handed orthonormal frame. Column i is the unit eigenvector
        for moments[i]. Axis signs are arbitrary. Within a repeated
        eigenspace the basis is non-unique, including for a zero tensor.

    Examples
    --------
    >>> frame = PrincipalAxes(source=InertiaTensor())
    >>> moments, axes = frame(sim)  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.PrincipalAxes"

    def process(self, value: SimArray) -> tuple[SimArray, np.ndarray]:
        if not isinstance(value, SimArray):
            raise TypeError("PrincipalAxes requires a SimArray with inertia units.")
        # Validate the dimensions while keeping the caller's units.
        value.units.ratio("Msol kpc^2")
        matrix = np.asarray(value)
        if (
            matrix.shape != (3, 3)
            or matrix.dtype.kind not in "iuf"
            or not np.isfinite(matrix).all()
            or not np.array_equal(matrix, matrix.T)
        ):
            raise ValueError("Expected a finite, real, symmetric 3 by 3 tensor.")
        moments, axes = np.linalg.eigh(matrix.astype(float, copy=False))
        # A point or a line through the origin has a true zero moment.
        tolerance = 8 * np.finfo(float).eps * np.max(np.abs(moments))
        if moments[0] < -tolerance:
            raise ValueError("Inertia tensors cannot have negative principal moments.")
        np.maximum(moments, 0, out=moments)
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        return SimArray(moments, value.units), axes
