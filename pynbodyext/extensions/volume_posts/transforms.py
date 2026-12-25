"""Smooth and differentiate a measured Cartesian volume."""

from __future__ import annotations

from dataclasses import dataclass

from pynbody.array import SimArray  # noqa: TC002 - public annotations

from pynbodyext.calculate.bins.volumes import VolumeData, VolumeTransform
from pynbodyext.util._type import UnitLike  # noqa: TC001 - public annotations


@dataclass(frozen=True)
class VolumeSmooth(VolumeTransform, name="smooth"):
    """Smooth a Cartesian scalar field with a Gaussian in physical distance.

    Parameters
    ----------
    sigma : length
        Nonnegative Gaussian standard deviation in kpc. Zero leaves values
        unchanged.
    field : str, default "values"
        Name of the scalar column in the volume.

    Returns
    -------
    VolumeData
        Applying the transform gives a new volume with the smoothed column in the
        original units.

    See Also
    --------
    VolumeGradient : Differentiate the resulting field.

    Notes
    -----
    Use a grid with uniform spacing along each axis for nonzero smoothing. Convert
    sigma to cell units separately per axis. Divide the filtered finite values by
    the filtered support. Periodic boundaries wrap. Original missing cells remain
    NaN.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeSmooth
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> out = VolumeSmooth(0.5).apply(data)
    >>> a, b = out["values"][:, 0, 0]
    >>> assert 4 < a < b < 5
    >>> np.testing.assert_allclose(data["values"][:, 0, 0], [4, 5])
    """

    sigma: float | UnitLike | SimArray
    field: str = "values"

    def __post_init__(self) -> None:
        from pynbodyext.calculate.bins._volume_ops import _sigma_kpc

        object.__setattr__(self, "sigma", _sigma_kpc(self.sigma))

    def process(self, value: VolumeData) -> VolumeData:
        """Smooth the selected field with a physical Gaussian while retaining missing cells."""
        from pynbodyext.calculate.bins._volume_ops import smooth_volume

        return smooth_volume(value, self.sigma, self.field)


@dataclass(frozen=True)
class VolumeGradient(VolumeTransform, name="gradient"):
    """Compute one partial derivative at Cartesian cell centres per physical kpc.

    Parameters
    ----------
    axis : {"x", "y", "z"}
        Physical Cartesian axis, independent of storage order.
    field : str, default "values"
        Name of the scalar column in the volume.

    Returns
    -------
    VolumeData
        Applying this transform replaces the selected column in a new grid by a
        derivative in field units per kpc.

    See Also
    --------
    VolumeSmooth : Reduce small-scale fluctuations before differentiating.

    Notes
    -----
    Use at least two cells along the selected axis. Interior finite differences
    combine adjacent secant slopes using centre separations. Finite boundaries use
    one-sided differences, periodic boundaries wrap. Missing stencil values can
    invalidate the gradient.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.volumes import VolumeGradient
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> z = Bin1D("z", edges=[0, 1])
    >>> volume = (x @ y @ z)["mass.sum.density"].volume
    >>> data = volume(sim)
    >>> out = VolumeGradient("x").apply(data)
    >>> np.testing.assert_allclose(out["values"].in_units("Msol kpc^-4"), 1)
    """

    axis: str
    field: str = "values"

    def process(self, value: VolumeData) -> VolumeData:
        """Differentiate a volume field along the selected physical axis in units per kpc."""
        from pynbodyext.calculate.bins._volume_ops import gradient_volume

        return gradient_volume(value, self.axis, self.field)
