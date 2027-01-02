"""Image morphology, segmentation and isophotal measurements."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins.images import (
    ImageData,
    ImagePost,
    IsophoteList,
    MaskLike,
    _isophote_list_type,  # noqa: F401 - resolve IsophoteList on inspection
    _mask_type,  # noqa: F401 - resolve MaskLike on inspection
    _Masked,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)
from pynbodyext.util._integers import as_integer
from pynbodyext.util._type import UnitLike  # noqa: TC001 - public annotations
from pynbodyext.util.arrays import array_unit_source


@dataclass(frozen=True)
class Gini(_Masked, ImagePost[float], name="gini"):
    """Measure inequality of absolute linear fluxes in a segmented image.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.
    surface_brightness : bool, optional
        Multiply values by pixel area before measuring the flux distribution.

    Returns
    -------
    float
        Dimensionless inequality, zero for equal fluxes.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    For n sorted absolute fluxes f_i (i starts at 1) use
    sum((2i-n-1) f_i) / ((n-1) sum(f_i)). Include measured zeros and
    exclude nonfinite pixels. Require n >= 2 and positive total absolute flux.

    Examples
    --------
    >>> from pynbodyext.calculate import Gini
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[0.0, 0.0], [0.0, 2.0]])
    >>> assert Gini().apply(image) == 1.0
    """

    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        """Compute the Gini coefficient of absolute pixel flux within the selected region."""
        return value.gini(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class M20(_Masked, ImagePost[float], name="m20"):
    """Measure the concentration of the brightest fifth of an image by second moments.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.
    surface_brightness : bool, optional
        Multiply values by pixel area before measuring the flux distribution.

    Returns
    -------
    float
        Base-ten logarithm of the moment ratio.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    About the flux centroid, M_i = f_i |r_i - r_c|². Compute
    log10(sum_bright M_i / sum_all M_i), accumulating whole pixels and
    all ties at the 20% cutoff. Require nonnegative flux and positive total
    moment. A zero numerator gives negative infinity.

    Examples
    --------
    >>> from pynbodyext.calculate import M20
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[1.0, 0.0], [0.0, 3.0]])
    >>> assert M20().apply(image) < 0
    """

    mask: MaskLike = None
    surface_brightness: bool = False

    def process(self, value: ImageData) -> float:
        """Return the log fraction of the second moment contributed by the brightest 20% of flux."""
        return value.m20(mask=self.mask, surface_brightness=self.surface_brightness)


@dataclass(frozen=True)
class ImageClumps(ImagePost[dict[str, np.ndarray]], name="clumps"):
    """Segment connected bright pixels in an oriented image and measure their morphology.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower cutoff in image units.
    connectivity : {4, 8}, default 8
        Connect edge neighbours only or include diagonals.
    min_pixels : int, default 1
        Minimum number of pixels in a retained region.
    surface_brightness : bool, default False
        Convert surface brightness to pixel flux using pixel areas for the
        morphology calculation.

    Returns
    -------
    dict
        Applying to ImageData yields image-order labels, member counts, Gini and
        M20 per retained region.

    See Also
    --------
    Isophote : Measure one brightness selection without separating components.

    Notes
    -----
    Group finite pixels at or above the cutoff before rejecting small components.
    Connectivity determines whether corner contacts merge regions. For a bin-order
    map select its image first.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import ImageClumps
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> out = ImageClumps(4).apply(image)
    >>> np.testing.assert_array_equal(out["count"], [2])
    """

    threshold: float | UnitLike
    connectivity: int = 8
    min_pixels: int = 1
    surface_brightness: bool = False

    def process(self, value: ImageData) -> dict[str, np.ndarray]:
        """Measure connected regions meeting the brightness threshold and minimum pixel count."""
        return value.clumps(
            self.threshold,
            connectivity=self.connectivity,
            min_pixels=self.min_pixels,
            surface_brightness=self.surface_brightness,
        )


Clumps = ImageClumps


@dataclass(frozen=True)
class Isophote(ImagePost[dict[str, Any]], name="isophote"):
    """Measure the unweighted geometric shape of a brightness-selected image region.

    Parameters
    ----------
    threshold : scalar
        Inclusive lower limit in image units.
    upper : scalar, optional
        Exclusive upper limit for a brightness band.

    Returns
    -------
    dict
        Applying to ImageData returns area, centroid, axis_ratio, ellipticity and
        pa_deg.

    See Also
    --------
    ImageClumps : Measure separate connected regions.

    Notes
    -----
    The selection includes all qualifying pixels, even disconnected ones. Compute
    area moments of the pixel rectangles including their finite widths.
    Ellipticity is one minus the ratio of minor to major RMS extent. A round or
    empty region has no defined position angle.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import Isophote
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> out = Isophote(4).apply(image)
    >>> np.testing.assert_allclose(out["area"], 2)
    >>> np.testing.assert_allclose(out["axis_ratio"], 0.5)
    """

    threshold: float | UnitLike
    upper: float | UnitLike | None = None

    def process(self, value: ImageData) -> dict[str, Any]:
        """Measure the geometry of pixels at or above the threshold and below any upper bound."""
        return value.isophote(self.threshold, upper=self.upper)


@dataclass(frozen=True)
class FitIsophotes(_Masked, ImagePost[IsophoteList], name="fit_isophotes", version=5):
    """Fit elliptical isophotes to a scalar image and measure the radial intensity profile.

    Use apply(image) for measured pixels or bind to an ImagePlan for replay.
    Evaluation requires the compiled extension. Supply linear intensities.

    Parameters
    ----------
    sma : float or sequence of float, optional
        One positive semi-major axis or a strictly increasing vector in
        x-axis units. Omit to generate radii from the image geometry.
    sma0 : float, optional
        Starting radius. Choose a member of an explicit sequence. On a
        generated grid the default is ten pixel widths within the limits.
    minsma, maxsma : float, optional
        Inclusive limits for generated radii in x-axis units. Defaults
        are two pixel widths and half the shorter image span.
    step : float, default 0.1
        Fractional increment, or a distance in x-axis units for linear steps.
    linear : bool, default False
        Add step between radii instead of multiplying by 1 + step.
    x0, y0 : float, optional
        Initial centre in common x-axis units. Defaults to the image centre.
    eps : float, default 0.2
        Initial ellipticity, one minus the minor-to-major axis ratio.
    pa : float, default 0
        Initial position angle in radians from +x towards +y, modulo pi.
    fix_center, fix_eps, fix_pa : bool, default False
        Hold the centre, ellipticity or position angle fixed respectively.
        Set all three to sample prescribed ellipses.
    method : {"auto", "classic", "simultaneous"}, default "auto"
        Classic corrects the largest free harmonic term at each step.
        Simultaneous updates all free geometry parameters together.
        Auto starts with classic and can switch to simultaneous updates
        when convergence is slow.
    sampling : {"polar", "eccentric"}, default "polar"
        Sample by polar angle or uniformly in eccentric anomaly.
        The same angular variable defines the harmonic basis.
    minit, maxit : int, optional
        Minimum and maximum iterations per fitted ring, default 10 and 50.
    conver : float, default 0.05
        Harmonic convergence tolerance relative to the residual scatter.
    fflag : float, default 0.7
        Minimum fraction of usable samples on each ring.
    nclip : int, default 0
        Number of intensity clipping passes per ring.
    sclip : float, default 3
        Clipping threshold in standard deviations.
    mask : image-like of bool, optional
        True includes a pixel. Raw masks use row y, column x order.
        The recipe copies the mask after aligning typed bin grids.
    threads : int, default 0
        Maximum OpenMP workers for this fit. Zero selects automatically,
        one runs serially. Runs record this limit separately from the recipe.

    Returns
    -------
    IsophoteList
        Select an individual ellipse by index or get_closest(sma).
        Arrays ordered by sma. Geometry includes x0 and y0 in x-axis units,
        ellipticity eps and angle pa in radians. The mean intens, rms and
        both intensity errors share image units. int_err holds the ellipse
        fixed. int_err_fit accounts for refitting the free geometry at
        fixed sma. The radial gradient grad is per x-axis unit.
        The dimensionless a3, b3, a4 and b4 measure higher harmonics.
        Inspect n_data, n_flag, n_iter, stop_code and valid for each ring.
        Formal errors account for shared pixels in bilinear interpolation
        and assume independent, equal-variance pixel noise. Fixed or
        unavailable estimates have NaN errors.

    See Also
    --------
    Isophote : Measure area moments of a brightness interval.

    Notes
    -----
    Bilinear intensity samples provide first and second harmonics for
    centre and shape corrections. All methods use a stable shape correction
    near a circle. The default pixel centres of a bare
    array are (column + 0.5, row + 0.5). Only converged fits (code 0)
    and fixed geometry (4) are valid. Other codes mark inadequate coverage
    (1), the iteration limit (2), insufficient or degenerate samples (3),
    or an unusable gradient or geometry (5).

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import FitIsophotes
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((41, 41))
    >>> image = ImageData(np.exp(-((x - 20) ** 2 + ((y - 20) / 0.8) ** 2) / 128))
    >>> profile = FitIsophotes([6.0, 10.0], fix_center=True, fix_eps=True, fix_pa=True).apply(image)
    >>> assert profile.valid.all() and profile[0].intensity > profile[1].intensity
    """

    sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None
    _: KW_ONLY
    sma0: float | None = None
    minsma: float | None = None
    maxsma: float | None = None
    step: float = 0.1
    linear: bool = False
    x0: float | None = None
    y0: float | None = None
    eps: float = 0.2
    pa: float = 0.0
    fix_center: bool = False
    fix_eps: bool = False
    fix_pa: bool = False
    method: str = "auto"
    sampling: str = "polar"
    minit: int = 10
    maxit: int = 50
    conver: float = 0.05
    fflag: float = 0.7
    nclip: int = 0
    sclip: float = 3.0
    mask: MaskLike = None
    threads: int = field(default=0, metadata={"post_execution_limit": True})

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or self.method not in ("auto", "classic", "simultaneous"):
            raise ValueError("method must be 'auto', 'classic' or 'simultaneous'.")
        if not isinstance(self.sampling, str) or self.sampling not in ("polar", "eccentric"):
            raise ValueError("sampling must be 'polar' or 'eccentric'.")
        threads = as_integer(self.threads, "threads", 0)
        if threads > 2**31 - 1:
            raise ValueError("threads exceeds the native integer range.")
        object.__setattr__(self, "threads", threads)
        super().__post_init__()
        if self.sma is None:
            return
        if np.ma.is_masked(self.sma) or units.has_unit(array_unit_source(self.sma)):
            raise ValueError("Supply unmasked sma values as bare numbers in x-axis units.")
        radii = np.asarray(self.sma)
        if radii.ndim > 1 or radii.dtype.kind not in "iuf":
            raise ValueError("sma must be a real scalar or one-dimensional sequence.")
        object.__setattr__(self, "sma", tuple(map(float, radii)) if radii.ndim else float(radii))

    def process(self, value: ImageData) -> IsophoteList:
        """Fit the selected radii using only the measured image and frozen settings."""
        return value.fit_isophotes(
            sma=self.sma,
            sma0=self.sma0,
            minsma=self.minsma,
            maxsma=self.maxsma,
            step=self.step,
            linear=self.linear,
            x0=self.x0,
            y0=self.y0,
            eps=self.eps,
            pa=self.pa,
            fix_center=self.fix_center,
            fix_eps=self.fix_eps,
            fix_pa=self.fix_pa,
            method=self.method,
            sampling=self.sampling,
            minit=self.minit,
            maxit=self.maxit,
            conver=self.conver,
            fflag=self.fflag,
            nclip=self.nclip,
            sclip=self.sclip,
            mask=self.mask,
            threads=self.threads,
        )
