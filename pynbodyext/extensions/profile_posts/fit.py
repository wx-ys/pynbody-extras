"""Fit a line to a detached finite profile in physical units."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins._values import linear_fit
from pynbodyext.calculate.bins.profiles import FitResult, ProfileData, ProfilePost
from pynbodyext.util.arrays import physical_quantity


@dataclass(frozen=True)
class Fit(ProfilePost[FitResult], name="fit"):
    """Fit one detached real-valued profile with equal weights at finite bin centres.

    Select one curve. The fit uses the current bin centres, with no interpolation
    through missing samples or weighting by bin width.

    Parameters
    ----------
    model : str, optional
        Only "linear" is supported.

    Returns
    -------
    FitResult
        Slope, intercept, validity mask and status, from apply(profile) or a bound plan.

    See Also
    --------
    ProfilePlan : Attach a fit to a selected field before evaluation.
    FitResult : Inspect status before using the fitted coefficients.

    Notes
    -----
    For valid coordinates x and y, a = sum((x-x̄)(y-ȳ))/sum((x-x̄)²)
    and b = ȳ - a x̄. Convert to physical units using the profile context.
    A nonfinite slope yields status "insufficient_data".

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> from pynbodyext.calculate import Fit
    >>> fit = Fit().apply(x(sim)["mass.sum"].profile)
    >>> assert fit.status == "ok" and abs(float(fit.slope) - 2) < 1e-10
    """

    model: str = "linear"

    def __post_init__(self) -> None:
        if self.model != "linear":
            raise ValueError("Supported model: linear. Register another fitter via ProfilePost.")

    def process(self, value: ProfileData) -> FitResult:
        """Fit a line to finite physical coordinates and return the slope, intercept and fit status."""
        if value.y.dtype.kind not in "iuf":
            raise ValueError("Linear fits require real-valued curves")
        mask = np.asarray(value.valid)
        coordinates = tuple(physical_quantity(v, value.context) for v in (value.x, value.y))
        x, y = (np.asarray(v, dtype=float)[mask] for v in coordinates)
        slope, intercept = linear_fit(x, y)
        status = "ok" if np.isfinite(slope) else "insufficient_data"
        ux, uy = (v.units if units.has_unit(v) else units.Unit("1") for v in coordinates)
        return FitResult(status=status, mask=mask, slope=SimArray(slope, uy / ux), intercept=SimArray(intercept, uy))
