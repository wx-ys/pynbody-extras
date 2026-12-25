"""Principal moments and right-handed axes of a detached inertia tensor."""

from typing import Any  # noqa: F401 - generated source annotation

import numpy as np
from pynbody.array import SimArray

# The generated PrincipalAxes constructor inherits source's Param annotation.
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation

__all__ = ["PrincipalAxes"]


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
