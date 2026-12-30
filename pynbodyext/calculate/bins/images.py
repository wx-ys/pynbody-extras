"""Post operations for one image. Resolve image types on demand for calculator nodes and stored values."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public image metadata
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import numpy as np

from pynbodyext.calculate.bins._adapters.photometry import PhotometrySettings as PhotometrySettings
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.util._image_views import image_views
from pynbodyext.util._type import ImageWidth, UnitLike  # noqa: TC001 - public annotations
from pynbodyext.util.arrays import array_unit_source

__catalog_system__ = "image"

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData, IsophoteList, KinemetryProfile
    from pynbodyext.imaging.image._types import MaskLike
    from pynbodyext.imaging.photometry import PhotometricFit
else:
    from typing import ForwardRef

    # Loading the calculator must leave the drawing stack unloaded.
    ImageData = ForwardRef("image_type()")
    IsophoteList = ForwardRef("_isophote_list_type()")
    KinemetryProfile = ForwardRef("_kinemetry_profile_type()")
    MaskLike = ForwardRef("_mask_type()")
    PhotometricFit = ForwardRef("photometric_fit_type()")


def photometric_fit_type() -> type[PhotometricFit]:
    """Resolve photometric results when an image declaration needs its type."""
    from pynbodyext.imaging.photometry import PhotometricFit

    return PhotometricFit


def _isophote_list_type() -> type[IsophoteList]:
    from pynbodyext.imaging.image import IsophoteList

    return IsophoteList


def _kinemetry_profile_type() -> type[KinemetryProfile]:
    from pynbodyext.imaging.image import KinemetryProfile

    return KinemetryProfile


def _mask_type() -> Any:
    from pynbodyext.imaging.image._types import MaskLike

    return MaskLike


T = TypeVar("T")


@cache
def image_type() -> type[ImageData]:
    """Resolve the image class without loading the plotting stack at startup."""
    from pynbodyext.imaging.image import ImageData

    return ImageData


def _install_post_view() -> None:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.image.ops import ImageOps

    previous = ImageData.views().get("post")
    if previous is not None and previous.__module__ != __name__:
        return

    class PluginView(ImageOps):
        """Apply registered image postprocessors to measured pixels, including morphology and smoothing.

        Notes
        -----
        The calculation package installs this view for measured images. For Gini
        sort n absolute pixel fluxes f_i with one-based ranks and compute
        sum((2i-n-1) f_i)/((n-1) sum(f_i)). Require at least two valid pixels and nonzero flux.

        Examples
        --------
        >>> import pynbodyext.calculate
        >>> import numpy as np
        >>> from pynbodyext.imaging.image.data import ImageData
        >>> image = ImageData(np.array([[1.0, 2.0], [3.0, 4.0]]))
        >>> np.testing.assert_allclose(image.post.gini(), 1 / 3)
        """

        _builtin_post = True

        def __dir__(self) -> list[str]:
            return sorted(ImagePost.available())

        def __getattr__(self, name: str) -> Any:
            return getattr(PostNamespace(ImagePost.available, self.image), name)

    # A retry replaces only the view left behind by this same owner.
    ImageData.register_ops("post", PluginView, overwrite=previous is not None)


class ImagePost(Post["ImageData", T], Generic[T], _host=True):
    """Define a reusable measurement on an oriented image.

    Returns
    -------
    object
        The concrete process method sets the output type. Use apply(image) for a
        measured value or bind a source calculator to defer evaluation.

    See Also
    --------
    ImageTransform : Return another chainable image.

    Notes
    -----
    Implement process on a named subclass. Operations receive an ImageData value
    with a read-only pixel view in row, column order. The example checks one
    existing subclass without modifying the registration table.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import ImagePost, Isophote
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> op = Isophote(4)
    >>> assert isinstance(op, ImagePost)
    >>> np.testing.assert_allclose(op.apply(image)["area"], 2)
    """

    family = "image"

    def apply(self, value: ImageData) -> T:
        """Validate the image and give the operation a read-only view of its pixels."""
        if not isinstance(value, image_type()):
            raise TypeError("ImagePost requires an ImageData. Select a 2-D field and use .image.")
        pixels = value.data.view()
        pixels.flags.writeable = False
        # A reversed display axis is identified by its explicit extent.
        return super().apply(replace(value, data=pixels))


class ImagePlan(BoundPost["ImageData"]):
    """Bind an image-producing operation to a calculator for replay and further analysis.

    Parameters
    ----------
    operation : str
        Registered operation identifier, supplied by the binding operation.
    version : int
        Operation revision required when reconstructing the recipe.
    _config : dict
        Serialized operation settings. Use the public binding syntax below.
    source : calculator
        Measurement or image plan required by the bound operation.

    Returns
    -------
    ImageData
        .run(sim).value returns an oriented image with physical geometry when the
        input provides it.

    See Also
    --------
    ImageTransform : Preserve image operations when defining a transformation.

    Notes
    -----
    Select .image on a planned two-dimensional field. Bind additional transforms
    such as PSF convolution before running the plan. Scalar measurements like Gini
    consume the image and return their own result type.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.images import ImagePlan
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)["mass.sum"].image
    >>> assert isinstance(image, ImagePlan)
    >>> np.testing.assert_allclose(image(sim).data, [[4, 5]])
    """

    signature_name = "pynbodyext.calculate.ImagePlan"

    @property
    def post(self) -> PostNamespace:
        """Access registered image operations bound to this image plan."""
        return PostNamespace(ImagePost.available, self)

    def psf(self, *, fwhm: ImageWidth, mask: MaskLike = None) -> ImagePlan:
        """Plan a Gaussian point-spread convolution using its full width at half maximum.

        Parameters
        ----------
        fwhm : scalar or pair
            Width in axis units on a regular grid and pixels otherwise.
            A physical quantity requires two uniform axes with units.
        mask : array-like of bool, optional
            True selects pixels in image order (y, x).

        Returns
        -------
        ImagePlan
            Evaluates to an ImageData with the original pixel geometry.

        Notes
        -----
        Convolve with a unit-sum Gaussian kernel of dispersion
        FWHM / sqrt(8 ln 2). The output covers the original detector.
        Check edge losses before integrating the blurred flux.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> blurred = plan.psf(fwhm=1.0)(sim).data
        >>> assert blurred.shape == (1, 2) and np.all(blurred > 0)
        """
        return self.post.psf(fwhm=fwhm, mask=mask)

    def smooth(self, *, sigma: ImageWidth, mask: MaskLike = None) -> ImagePlan:
        """Plan Gaussian image smoothing at the specified standard deviation.

        Parameters
        ----------
        sigma : scalar or pair
            Width in axis units on a regular grid and pixels otherwise.
            A physical quantity requires two uniform axes with units.
        mask : array-like of bool, optional
            True selects pixels in image order (y, x).

        Returns
        -------
        ImagePlan
            Evaluates to a smoothed ImageData on the same grid.

        Notes
        -----
        An isotropic kernel gives offsets d relative weight
        exp(-d² / (2 sigma²)). The filter reflects values at the boundary.
        Sigma specifies the extra smoothing applied to the input image.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> pixels = plan.smooth(sigma=0.5)(sim).data
        >>> assert np.all((pixels > 4) & (pixels < 5))
        """
        return self.post.smooth(sigma=sigma, mask=mask)

    def noise(self, *, sigma: float, seed: int, mask: MaskLike = None) -> ImagePlan:
        """Append Gaussian image noise with a specified standard deviation and random seed.

        Parameters
        ----------
        sigma : float
            Standard deviation in image value units.
        seed : int
            Nonnegative integer stored in the recipe.
        mask : array-like of bool, optional
            True selects pixels in image order (y, x).

        Returns
        -------
        ImagePlan
            Evaluates to a noisy ImageData on the same grid.

        Notes
        -----
        For each selected finite pixel add a Gaussian deviate with mean
        zero and variance sigma². Reuse the seed and the same input and
        selection to repeat the realization.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> trial = plan.noise(sigma=0.2, seed=7)
        >>> np.testing.assert_array_equal(trial(sim).data, trial(sim).data)
        """
        return self.post.noise(sigma=sigma, seed=seed, mask=mask)

    def gini(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> BoundPost[float]:
        """Plan a Gini measurement of absolute flux inequality over the selected pixels.

        Parameters
        ----------
        mask : array-like of bool, optional
            True selects pixels in image order (y, x).
        surface_brightness : bool, default False
            Multiply intensities by pixel area to obtain fluxes for morphology.

        Returns
        -------
        BoundPost
            Evaluates to a dimensionless scalar from zero to one.

        Notes
        -----
        Sort the n selected finite absolute fluxes f_i in ascending order,
        including zeros. For ranks i starting at one, compute
        sum((2i-n-1) f_i) / ((n-1) sum(f_i)). Require n >= 2 and
        positive total absolute flux.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> inequality = plan.gini()
        >>> np.testing.assert_allclose(inequality(sim), 1 / 9)
        """
        return self.post.gini(mask=mask, surface_brightness=surface_brightness)

    def m20(self, *, mask: MaskLike = None, surface_brightness: bool = False) -> BoundPost[float]:
        """Plan the M20 measurement of second moments in the brightest fifth of the image flux.

        Parameters
        ----------
        mask : array-like of bool, optional
            True selects pixels in image order (y, x).
        surface_brightness : bool, default False
            Multiply intensities by pixel area to obtain fluxes for morphology.

        Returns
        -------
        BoundPost
            Evaluates to a logarithmic moment fraction, -inf at zero numerator.

        Notes
        -----
        Use nonnegative finite fluxes f_i and distances r_i from the flux
        centroid in compatible spatial units. For M_i = f_i r_i² return
        log10(sum_bright M_i / sum_all M_i). Take whole pixels from brightest
        through 20% of the flux, including ties. Both total flux and total
        moment must be positive.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> moment = plan.m20()
        >>> np.testing.assert_allclose(moment(sim), np.log10(4 / 9))
        """
        return self.post.m20(mask=mask, surface_brightness=surface_brightness)

    def isophote(
        self, threshold: float | UnitLike, *, upper: float | UnitLike | None = None
    ) -> BoundPost[dict[str, Any]]:
        """Plan a geometric shape measurement for pixels in the requested brightness interval.

        Parameters
        ----------
        threshold : scalar
            Inclusive lower cutoff in image units.
        upper : scalar, optional
            Exclusive upper cutoff above threshold. Omit for no upper bound.

        Returns
        -------
        BoundPost
            Evaluates to area, centroid, axis_ratio, ellipticity and pa_deg in a dict.

        Notes
        -----
        Combine all selected pixels, including disconnected regions.
        Weight the centroid and second moments by pixel area, adding each
        rectangle's internal variance of width² / 12 along each axis.
        For principal RMS lengths a >= b, ellipticity is 1 - b/a.
        A round or empty selection has undefined position angle.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> band = plan.isophote(4, upper=5)(sim)
        >>> np.testing.assert_allclose(band["area"], 1)
        >>> np.testing.assert_allclose(band["centroid"], [0.5, 0.5])
        """
        return self.post.isophote(threshold=threshold, upper=upper)

    def decompose(
        self,
        model: str | dict[str, Any] = "sersic",
        *,
        kind: str = "auto",
        objective: str = "auto",
        surface_brightness: bool | None = None,
        psf: Any = None,
        psf_oversample: int = 1,
        mask: MaskLike = None,
        variance: Any = None,
        covariance: Any = None,
        noise_power: Any = None,
        background: Any = 0.0,
        aperture: MaskLike = None,
        softening: Any = None,
        sky: bool | str = False,
        shared_center: bool | None = None,
        fixed: dict[str, Any] | None = None,
        bounds: dict[str, tuple[Any, Any]] | None = None,
        ties: dict[str, str] | None = None,
        order: int = 2,
        starts: int = 1,
        seed: int = 0,
        max_nfev: int = 150,
        backend: str = "auto",
    ) -> BoundPost[PhotometricFit]:
        """Plan a forward fit of projected structure on this image.

        Parameters
        ----------
        model : str or mapping, optional
            One profile, a bulge+disk or bulge+disk+bar preset, or a mapping
            of named components with initial values.
        kind : {"auto", "light", "mass"}, optional
            Physical interpretation of the fitted source fractions.
        objective : str, optional
            Auto uses Gaussian residuals with known noise and linear residuals
            otherwise. Choose asinh for softening or poisson for raw counts.
        surface_brightness : bool, optional
            Interpret pixels as averages per squared x-axis unit.
        psf : array-like, optional
            Odd, nonnegative response kernel in row and column order.
        psf_oversample : int, optional
            Kernel samples along each detector pixel axis, one by default.
        mask, aperture : image-like of bool, optional
            True selects pixels for fitting and for aperture sums respectively.
        variance : scalar or map, optional
            Independent variances in squared image units.
        covariance, noise_power : array-like, optional
            Fixed Gaussian covariance in flattened image order or periodic
            covariance eigenvalues in FFT order. Each replaces variance.
        background : scalar or map, optional
            Known additive background in the same units as the pixels.
        softening : scalar, optional
            Positive intensity scale for the asinh objective.
        sky : bool or str, optional
            Fit a constant with True or a plane with "plane".
        shared_center : bool, optional
            Share centres, enabled by default for presets.
        fixed, bounds, ties : mappings, optional
            Qualified parameters mapped to values, limits or other names.
        order : int, optional
            Quadrature order outside refined pixels.
        starts, seed, max_nfev : int, optional
            Trial count, random seed and nonlinear evaluation limit per trial.
        backend : {"auto", "joint", "projected", "projected_jacobian"}, optional
            Joint fitting or elimination of linear coefficients.

        Returns
        -------
        BoundPost[PhotometricFit]
            Evaluating the plan yields source fractions, maps and diagnostics.

        Notes
        -----
        Fit linear images before any display stretch. Supply the measured PSF
        to the model. For joint fitting bind JointPhotometry to a Pipeline.

        Examples
        --------
        >>> from pynbodyext.calculate import Bin1D
        >>> x, y = (Bin1D(k, -5, 5, 16) for k in "xy")
        >>> plan = (x @ y)["mass.sum"].image.decompose("disk", kind="mass")
        >>> assert plan.operation == "image.decompose"
        """
        return self.post.decompose(
            model=model,
            kind=kind,
            objective=objective,
            surface_brightness=surface_brightness,
            psf=psf,
            psf_oversample=psf_oversample,
            mask=mask,
            variance=variance,
            covariance=covariance,
            noise_power=noise_power,
            background=background,
            aperture=aperture,
            softening=softening,
            sky=sky,
            shared_center=shared_center,
            fixed=fixed,
            bounds=bounds,
            ties=ties,
            order=order,
            starts=starts,
            seed=seed,
            max_nfev=max_nfev,
            backend=backend,
        )

    def fit_isophotes(
        self,
        sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
        *,
        sma0: float | None = None,
        minsma: float | None = None,
        maxsma: float | None = None,
        step: float = 0.1,
        linear: bool = False,
        x0: float | None = None,
        y0: float | None = None,
        eps: float = 0.2,
        pa: float = 0.0,
        fix_center: bool = False,
        fix_eps: bool = False,
        fix_pa: bool = False,
        method: str = "auto",
        sampling: str = "polar",
        minit: int = 10,
        maxit: int = 50,
        conver: float = 0.05,
        fflag: float = 0.7,
        nclip: int = 0,
        sclip: float = 3.0,
        mask: MaskLike = None,
        threads: int = 0,
    ) -> BoundPost[IsophoteList]:
        """Plan an elliptical isophote fit to a scalar image at one or more radii.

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
            one runs serially. A positive limit is recorded for replay.

        Returns
        -------
        BoundPost
            Evaluation returns an IsophoteList in increasing radius order.
            Use valid and stop_code to select reliable rows before
            interpreting the geometry, intensity and harmonic coefficients.
            The mean intensity errors int_err and int_err_fit are in image
            units. The former holds the fitted ellipse fixed and the latter
            accounts for refitting the free geometry at fixed sma.

        See Also
        --------
        pynbodyext.calculate.FitIsophotes : Use the same fit on a saved image.

        Notes
        -----
        The compiled extension samples each ellipse with bilinear interpolation.
        The first two harmonics guide the geometry corrections. Both the
        inward and outward fits start from the selected seed radius.
        All methods use a stable shape correction near a circle. Replay
        preserves the update method and the angular sampling convention.

        Examples
        --------
        >>> from pynbodyext.calculate import Bin1D, CalculatorBase
        >>> plan = (Bin1D("x", 0, 40, 40) @ Bin1D("y", 0, 32, 32))["mass.sum"].image
        >>> fit = plan.fit_isophotes([5.0, 8.0, 11.0], sma0=8.0)
        >>> assert CalculatorBase.from_key(fit.signature_key).operation == "image.fit_isophotes"
        """
        return self.post.fit_isophotes(
            sma=sma,
            sma0=sma0,
            minsma=minsma,
            maxsma=maxsma,
            step=step,
            linear=linear,
            x0=x0,
            y0=y0,
            eps=eps,
            pa=pa,
            fix_center=fix_center,
            fix_eps=fix_eps,
            fix_pa=fix_pa,
            method=method,
            sampling=sampling,
            minit=minit,
            maxit=maxit,
            conver=conver,
            fflag=fflag,
            nclip=nclip,
            sclip=sclip,
            mask=mask,
            threads=threads,
        )

    def kinemetry(
        self,
        sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None,
        *,
        x0: float | None = None,
        y0: float | None = None,
        pa_deg: float | None = None,
        q: float | None = None,
        q_bounds: tuple[float, float] = (0.2, 1.0),
        n_samples: int | None = None,
        min_coverage: float = 0.75,
        min_k1: float = 0.0,
        mask: MaskLike = None,
        error: np.typing.ArrayLike | None = None,
        error_bins: np.typing.ArrayLike | None = None,
    ) -> BoundPost[KinemetryProfile]:
        """Plan a radial Kinemetry fit to a line-of-sight velocity image.

        Parameters
        ----------
        sma : scalar, sequence or SimArray, optional
            Positive, increasing semimajor axes in x-axis units or compatible
            physical lengths. By default sample (j + 1.1**j) pixel widths from
            j = 1 to half the shorter detector span.
        x0, y0 : float, optional
            Fixed centre in common x-axis units. Defaults to the image midpoint.
        pa_deg : float, optional
            Fix the harmonic reference angle from +x towards +y in degrees.
            Omit to search all orientations at each radius.
        q : float, optional
            Fix the minor-to-major ratio in (0, 1]. Omit to fit it per ring.
        q_bounds : pair of float, optional
            Inclusive limits for a free q, default (0.2, 1.0).
        n_samples : int, optional
            Even number of equally spaced eccentric anomalies from 12 to 65536.
            By default use about one sample per pixel of a circle, with 32 to 4096 points.
        min_coverage : float, optional
            Required fraction of usable samples in (0, 1], default 0.75.
        min_k1 : float, optional
            Rotation floor in input velocity units, default zero. At or below
            this amplitude suppress the receding angle and k5_over_k1.
        mask : array-like, optional
            True includes a pixel. Raw masks use image order, typed bin masks
            use bin order. All four interpolation neighbours must be usable.
        error : array-like, optional
            One-sigma errors of the mean velocity per pixel in
            image units or a compatible SimArray. Nonpositive or nonfinite
            errors exclude pixels. Omit for unweighted harmonic fits.
        error_bins : integer array, optional
            Labels for shared velocity errors, in the same order as error.
            Pixels in one nonnegative bin share a single error source.
            Use -1 outside the footprint. Omit for independent pixels.

        Returns
        -------
        BoundPost[KinemetryProfile]
            A recipe returning one row per requested semimajor axis.
            Read pa_deg for the receding side, q for the flattening,
            k1 for the rotation amplitude and k5_over_k1 for deviations.
            Inspect valid, coverage and stop_code before interpreting them.

        Notes
        -----
        The native solver minimizes the norm of A1, A3 and B3 on
        independent rings. Fit A0 and odd sine and cosine terms through
        order five in the frame of axis_pa_deg. A negative B1 reverses
        the directed PA. Angular errors from refitting are excluded.

        Examples
        --------
        >>> from pynbodyext.calculate import Bin1D, CalculatorBase
        >>> sky = Bin1D("x", -8, 8, 64) @ Bin1D("y", -6, 6, 48)
        >>> rings = sky["los_velocity"].image.kinemetry([2, 3, 4])
        >>> assert CalculatorBase.from_key(rings.signature_key).operation == "image.kinemetry"
        """
        return self.post.kinemetry(
            sma=sma,
            x0=x0,
            y0=y0,
            pa_deg=pa_deg,
            q=q,
            q_bounds=q_bounds,
            n_samples=n_samples,
            min_coverage=min_coverage,
            min_k1=min_k1,
            mask=mask,
            error=error,
            error_bins=error_bins,
        )

    def clumps(
        self,
        threshold: float | UnitLike,
        *,
        connectivity: int = 8,
        min_pixels: int = 1,
        surface_brightness: bool = False,
    ) -> BoundPost[dict[str, np.ndarray]]:
        """Plan a connected-pixel clump measurement with a threshold and minimum size.

        Parameters
        ----------
        threshold : scalar
            Inclusive lower cutoff in image units.
        connectivity : {4, 8}, default 8
            Join edge neighbours with 4 or also corner neighbours with 8.
        min_pixels : int, default 1
            Minimum number of pixels in a retained region.
        surface_brightness : bool, default False
            Multiply intensities by pixel area to obtain fluxes for morphology.

        Returns
        -------
        BoundPost
            Evaluates to a dict with labels in (y, x) order and per-region
            count, gini and m20 arrays.

        Notes
        -----
        Connect finite pixels at or above threshold, then discard components
        smaller than min_pixels. For positive label k, count[k-1] is the
        number of pixels in that region. Zero marks the background.

        Examples
        --------
        Use an ImagePlan called plan whose output on sim has one row
        with adjacent unit-square pixels containing 4 and 5 Msol.

        >>> import numpy as np
        >>> groups = plan.clumps(4, min_pixels=2)(sim)
        >>> np.testing.assert_array_equal(groups["count"], [2])
        >>> np.testing.assert_allclose(groups["gini"], [1 / 9])
        """
        return self.post.clumps(
            threshold=threshold, connectivity=connectivity, min_pixels=min_pixels, surface_brightness=surface_brightness
        )


class ImageTransform(ImagePost["ImageData"]):
    """Define an image operation whose output supports further image processing.

    Returns
    -------
    ImageData
        A concrete transformation produces an image on direct application and an
        ImagePlan when bound to a calculator.

    See Also
    --------
    ImagePlan : Bind transformations and subsequent measurements.

    Notes
    -----
    Implement process with a new image result, preserving or explicitly updating
    its pixel geometry. Input pixels are read-only. For a statistic with a scalar
    or tabular result, subclass ImagePost.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate import ImageTransform, Smooth
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> op = Smooth(sigma=0.5)
    >>> assert isinstance(op, ImageTransform)
    >>> out = op.apply(image)
    >>> assert out.data.shape == (1, 2)
    >>> assert np.isfinite(out.data).all()
    """

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, ImageData]) -> ImagePlan:
        """Bind an image transformation to a source calculator and return a chainable image plan."""
        return cast("ImagePlan", super().__call__(source))


@dataclass(frozen=True)
class AsImage(Post[Any, "ImageData"], name="as_image"):
    """Convert a measured two-dimensional field into an image in detector row and column order.

    Returns
    -------
    ImageData
        A measured image with the first bin coordinate horizontal and the
        second vertical. Binding a field calculator produces an image plan.

    Notes
    -----
    A two-axis scalar field is indexed by first and second bin axis. The
    adapter transposes the field to row and column order, preserving physical
    edges and units. No line-of-sight projection is applied here.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> x, y = (Bin1D(k, edges=[0, 1, 2]) for k in "xy")
    >>> plan = (x @ y)["mass.sum"].image
    >>> assert plan.operation == "value.as_image"
    """

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def process(self, value: Any) -> ImageData:
        """Read the measured field's oriented image representation."""
        return value.image


class _Masked:
    mask: MaskLike

    def __post_init__(self) -> None:
        if self.mask is not None:
            from pynbodyext.imaging.image._arrays import aligned_mask

            # Preserve (row, column) orientation through signature round trips.
            mask = np.array(aligned_mask(self.mask), copy=True)
            mask.flags.writeable = False
            object.__setattr__(self, "mask", mask)


def projection_image(result: Mapping[str, Any], field: str, *, band: str | None = None) -> ImageData:
    """Read a named map in bin order, retaining physical pixel edges."""
    explicit_xy = {"x_axis", "y_axis", "x_edges", "y_edges"}
    if explicit_xy <= result.keys():
        horizontal, vertical = result["x_axis"], result["y_axis"]
        x, y = result["x_edges"], result["y_edges"]
        if "axes" in result and "edges" in result and len(result["axes"]) == 2:
            if (
                tuple(result["axes"]) != (horizontal, vertical)
                or len(result["edges"]) != 2
                or any(
                    getattr(a, "units", None) != getattr(b, "units", None) or not np.array_equal(a, b)
                    for a, b in zip((x, y), result["edges"], strict=True)
                )
            ):
                raise ValueError("The two projected grid descriptions conflict.")
    elif (
        not explicit_xy.intersection(result) and len(result.get("axes", ())) == 2 and len(result.get("edges", ())) == 2
    ):
        horizontal, vertical = result["axes"]
        x, y = result["edges"]
    else:
        raise ValueError("An image requires a two-dimensional projected grid.")
    values = result[field] if band is None else result["bands"][band][field]
    if np.ndim(values) != 2:
        raise ValueError(f"{field!r} is not a projection map.")
    # Keep masks and SimArray metadata through the single bin-to-image transpose.
    # An outer MaskedArray may lose a manually attached unit when transposed.
    raw = array_unit_source(values)
    return image_type()(
        data=np.asanyarray(values).T,
        x_edges=x,
        y_edges=y,
        x_label=horizontal,
        y_label=vertical,
        label=field if band is None else f"{band}.{field}",
        units=getattr(raw, "units", None),
    )


@dataclass(frozen=True)
class ProjectionImage(Post[dict[str, Any], "ImageData"], name="projection_image"):
    """Adapt a measured projection or a named energy band to an oriented image.

    Parameters
    ----------
    field : str
        Two-dimensional field in the measured mapping or band record.
    band : str, optional
        Band name selecting result["bands"][band].

    Returns
    -------
    ImageData
        Applying to a mapping yields a field with physical pixel boundaries, units
        and image-order data. Binding a source yields ImagePlan.

    See Also
    --------
    ImagePlan : Compose additional operations before execution.

    Notes
    -----
    Transpose the (horizontal, vertical) array to (row, column) order. The source
    must describe two consistent axes with their edges. This conversion does not
    resample the projected field.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.images import ProjectionImage
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> from pynbodyext.properties import ParticleDeposit
    >>> raw = ParticleDeposit(x @ y, method="ngp")(sim)
    >>> image = ProjectionImage("values").apply(raw)
    >>> np.testing.assert_allclose(image.data, [[4, 5]])
    """

    field: str
    band: str | None = None

    def _node_type(self) -> type[ImagePlan]:
        return ImagePlan

    def __call__(self, source: CalculatorBase[Any, dict[str, Any]]) -> ImagePlan:
        """Bind this projection field or band selection to a calculator as an image plan."""
        return cast("ImagePlan", super().__call__(source))

    def process(self, value: dict[str, Any]) -> ImageData:
        """Adapt the selected projection field or energy band to an oriented image."""
        return projection_image(value, self.field, band=self.band)


# A direct Voronoi projection can create ImageData before any bin is measured.
image_views.on_import(_install_post_view)
