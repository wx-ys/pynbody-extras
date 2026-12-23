"""Three-dimensional rotational inertia in the active particle frame."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

# The generated PrincipalAxes constructor inherits source's Param annotation.
from pynbodyext.calculate import CalculatorBase, Param, PostprocessorBase, PropertyBase  # noqa: F401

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
        ``.run(sim).value`` returns a symmetric 3 by 3 tensor in Msol kpc^2.
        An empty selection gives zero.

    See Also
    --------
    PrincipalAxes : Obtain principal moments and directions.

    Notes
    -----
    Each particle contributes m (|r|^2 Id - r r^T). Positions must be finite.
    Center and wrap the view explicitly before measuring. Use filters to
    select a family or aperture.

    Examples
    --------
    For a planar stellar selection stars, use the perpendicular-axis theorem.

    >>> from pynbodyext.properties import InertiaTensor
    >>> import numpy as np
    >>> matrix = InertiaTensor()(stars)
    >>> assert np.isclose(matrix[2, 2], matrix[0, 0] + matrix[1, 1])
    """

    signature_name = "pynbodyext.properties.InertiaTensor"

    mass_field: str = "mass"

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Assemble the classical inertia tensor about the current origin from positions and particle masses."""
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


def _symmetric_tensor(value: SimArray) -> tuple[np.ndarray, float]:
    """Return the symmetric part and a bound on the eigenvalue perturbation."""
    matrix = np.asarray(value)
    error = "Expected a finite, real, symmetric 3 by 3 tensor."
    if matrix.shape != (3, 3) or matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
        raise ValueError(error)
    # Compare integers before a potentially lossy conversion. This path also
    # handles zero tensors without dividing by a vanishing scale.
    if np.array_equal(matrix, matrix.T):
        return matrix.astype(float, copy=False), 0.0
    if matrix.dtype.kind != "f":
        raise ValueError(error)
    # Normalize before subtracting to avoid overflow for opposite signs.
    scale = np.max(np.abs(matrix))
    scaled = matrix / scale
    skew = np.max(np.abs(scaled - scaled.T))
    if skew > 8 * np.finfo(matrix.dtype).eps:
        raise ValueError(error)
    matrix = matrix.astype(float, copy=False)
    half = matrix * 0.5
    # Each row changes by at most two half-differences. Preserve equal
    # entries exactly, including subnormal values on the diagonal.
    return np.where(matrix == matrix.T, matrix, half + half.T), float(skew * scale)


@PostprocessorBase.dataclass
class PrincipalAxes(PostprocessorBase[tuple[SimArray, np.ndarray]]):
    """Diagonalize a three-dimensional inertia tensor.

    Parameters
    ----------
    source : calculator, keyword-only
        A calculator such as InertiaTensor returning a real symmetric
        3 by 3 SimArray with units of mass times length squared. Floating
        entries across the diagonal are averaged if they differ by at most
        eight input machine epsilons times the largest absolute entry.
        Integer tensors must be exactly symmetric.

    Returns
    -------
    moments : pynbody.array.SimArray
        The first item of ``.run(sim).value`` holds the principal moments
        in ascending order in the source units. Negative moments within
        roundoff of zero are clipped to zero. Larger negative moments
        indicate an invalid inertia tensor and raise ValueError.
    axes : numpy.ndarray
        Right-handed orthonormal frame. Column i is the unit eigenvector
        for moments[i]. Axis signs are arbitrary. Within a repeated
        eigenspace the basis is non-unique, including for a zero tensor.

    See Also
    --------
    InertiaTensor : Supply the upstream tensor.

    Notes
    -----
    Diagonalize the symmetric tensor with orthonormal eigenvectors. The
    direction of any individual axis in a degenerate subspace is arbitrary.
    Compare the subspace projector when principal moments coincide.

    Examples
    --------
    A centred planar stellar distribution gives a right-handed principal frame.

    >>> from pynbodyext.properties import PrincipalAxes
    >>> import numpy as np
    >>> from pynbodyext.properties import InertiaTensor
    >>> moments, axes = PrincipalAxes(source=InertiaTensor())(stars)
    >>> assert np.isclose(np.linalg.det(axes), 1)
    """

    signature_name = "pynbodyext.properties.PrincipalAxes"

    def process(self, value: SimArray) -> tuple[SimArray, np.ndarray]:
        """Diagonalize the symmetric inertia tensor and return ascending moments with their principal axes."""
        if not isinstance(value, SimArray):
            raise TypeError("PrincipalAxes requires a SimArray with inertia units.")
        # Validate the dimensions while keeping the caller's units.
        value.units.ratio("Msol kpc^2")
        matrix, correction = _symmetric_tensor(value)
        moments, axes = np.linalg.eigh(matrix)
        # A point or a line through the origin has a true zero moment.
        tolerance = correction + 8 * np.finfo(float).eps * np.max(np.abs(moments))
        if moments[0] < -tolerance:
            raise ValueError("Inertia tensors cannot have negative principal moments.")
        np.maximum(moments, 0, out=moments)
        if np.linalg.det(axes) < 0:
            axes[:, -1] *= -1
        return SimArray(moments, value.units), axes
