"""Three-dimensional rotational inertia in the active particle frame."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase

__all__ = ["InertiaTensor"]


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
