"""Spin and abundance measurements on detached profile columns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin annotation
from pynbody.array import SimArray

from pynbodyext.calculate.bins._measurements import _abundance
from pynbodyext.calculate.bins._measurements._stellar import (
    _LOG_FIELDS,
    _MOMENTUM,
    _NORTH,
    _from_components,
    _reference,
)
from pynbodyext.calculate.bins.profiles import AbundanceGradientResult, ProfileData, ProfilePost


@dataclass(frozen=True)
class SpinAngle(ProfilePost[SimArray], name="spin_angle", requires=_MOMENTUM, axis=("r", "rxy")):
    """Compare binned angular momentum with a fixed reference direction.

    Parameters
    ----------
    reference : array-like, default (0, 0, 1)
        Finite nonzero xyz vector in the angular momentum frame.

    Returns
    -------
    SimArray
        Applying to an aligned radial profile returns one angle in degrees per
        bin.

    See Also
    --------
    ProfileData : Retain all three components in one profile.

    Notes
    -----
    Use the three spin_angular_momentum components measured in a common centred
    position and velocity frame. For angular momentum L and reference vector n,
    cos(theta) = (L dot n) / (|L| |n|). The angle runs from 0 to 180 degrees.
    A vanishing angular momentum gives NaN. Only the saved components are needed
    when changing the reference direction.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. All particles move along +z at 1 km/s.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.stellar import SpinAngle
    >>> from pynbodyext.calculate import Bin1D
    >>> rings = Bin1D("rxy", edges=[0, 1, 2])
    >>> angles = rings(sim).profile.apply(SpinAngle())
    >>> np.testing.assert_allclose(angles.in_units("deg"), [90, 90])
    """

    reference: ArrayLike = _NORTH

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference", _reference(self.reference))

    def process(self, value: ProfileData) -> SimArray:
        """Measure each bin's angular momentum angle to the reference direction in degrees."""
        return _from_components(value.columns, self.reference, **value.context)


@dataclass(frozen=True)
class AbundanceGradient(ProfilePost[AbundanceGradientResult], name="abundance_gradient", axis=("r", "rxy")):
    """Fit a radial logarithmic abundance slope in dex per physical kpc.

    Parameters
    ----------
    fit_range_kpc : pair of float, optional
        Inclusive, increasing nonnegative midpoint limits in kpc. Omit to use
        the full curve.

    Returns
    -------
    AbundanceGradientResult
        Applying to a measured profile yields fit_count and gradient_dex_per_kpc.

    See Also
    --------
    AbundanceGradientResult : Check the number of contributing bins.

    Notes
    -----
    Use a single log_abundance or relative_abundance field from r or rxy bins. The
    stored provenance distinguishes logarithms from linear ratios. Fit finite
    midpoints with equal weights. For physical radii r and log abundances y,
    the fitted slope is sum((r - mean(r)) (y - mean(y))) / sum((r - mean(r))²).
    A constant solar reference shifts the intercept without changing the slope.
    Fewer than two usable points give NaN.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Set oxygen mass fractions [0.01, 0.01, 0.1] and
    hydrogen mass fraction 0.5.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.stellar import AbundanceGradient
    >>> from pynbodyext.calculate import Bin1D
    >>> rings = Bin1D("rxy", edges=[0, 1, 2])
    >>> query = rings.queries.abundance("O", "H")
    >>> profile = rings(sim)[query.log_abundance].profile
    >>> fit = AbundanceGradient().apply(profile)
    >>> np.testing.assert_allclose(fit.gradient_dex_per_kpc, 1)
    """

    fit_range_kpc: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _abundance.validate_fit_range(self.fit_range_kpc)

    def process(self, value: ProfileData) -> AbundanceGradientResult:
        """Fit a logarithmic abundance gradient in dex per physical kpc over the selected radii."""
        logarithm = np.asarray(value.y)
        key = next(iter(value.columns))
        if value.query_name(key) not in _LOG_FIELDS.values():
            raise ValueError("Select a log_abundance or relative_abundance curve for a gradient in dex per kpc.")
        lower = value.lower.in_units("kpc", **value.context)
        upper = value.upper.in_units("kpc", **value.context)
        return AbundanceGradientResult(_abundance.gradient(lower, upper, logarithm, self.fit_range_kpc))
