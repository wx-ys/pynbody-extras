"""Post operations for one image. Resolve image types on demand for calculator nodes and stored values."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public image metadata
from dataclasses import dataclass, replace
from functools import cache
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import numpy as np

from pynbodyext.calculate.interfaces import register_node_factory
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: TC001 - public annotations
from pynbodyext.calculate.nodes.post import BoundPost, Post, PostNamespace
from pynbodyext.util._image_views import image_views
from pynbodyext.util._type import ImageWidth, UnitLike  # noqa: TC001 - public annotations

if TYPE_CHECKING:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.image._types import MaskLike
else:
    from typing import ForwardRef

    # Loading the calculator must leave the drawing stack unloaded.
    ImageData = ForwardRef("image_type()")
    MaskLike = ForwardRef("_mask_type()")


def _mask_type() -> Any:
    from pynbodyext.imaging.image._types import MaskLike

    return MaskLike


T = TypeVar("T")


def _restore_image(payload: dict[str, Any]) -> ImageData:
    from pynbodyext.imaging.image.ops import ImageOp

    payload["ops"] = tuple(ImageOp(name, params) for name, params in payload["ops"])
    return image_type()(**payload)


register_node_factory("image_v1", _restore_image)


@cache
def image_type() -> type[ImageData]:
    """Resolve the image class without loading the plotting stack at startup."""
    from pynbodyext.imaging.image import ImageData

    return ImageData


def _install_post_view() -> None:
    from pynbodyext.imaging.image import ImageData
    from pynbodyext.imaging.image.ops import ImageOps

    if "post" not in ImageData.views():

        class PluginView(ImageOps):
            def __dir__(self) -> list[str]:
                return sorted(ImagePost.available())

            def __getattr__(self, name: str) -> Any:
                return getattr(PostNamespace(ImagePost.available, self.image), name)

        ImageData.register_ops("post", PluginView)


class ImagePost(Post["ImageData", T], Generic[T]):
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
    >>> from pynbodyext.calculate.bins.images import ImagePost, Isophote
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> y = Bin1D("y", edges=[0, 1])
    >>> image = (x @ y)(sim)["mass.sum"].image
    >>> op = Isophote(4)
    >>> assert isinstance(op, ImagePost)
    >>> np.testing.assert_allclose(op.apply(image)["area"], 2)
    """

    family = "image"

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__module__ != __name__:
            image_type()

    def apply(self, value: ImageData) -> T:
        """Validate the image and give the operation a read-only view of its pixels."""
        if not isinstance(value, image_type()):
            raise TypeError("ImagePost requires an ImageData. Select a 2-D field and use .image.")
        pixels = value.data.view()
        pixels.flags.writeable = False
        return super().apply(replace(value, data=pixels, extent=None))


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
        return PSF(fwhm, mask)(self)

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
        return Smooth(sigma, mask)(self)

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
        return Noise(sigma, seed, mask)(self)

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
        return Gini(mask, surface_brightness)(self)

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
        return M20(mask, surface_brightness)(self)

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
        return Isophote(threshold, upper)(self)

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
        return ImageClumps(threshold, connectivity, min_pixels, surface_brightness)(self)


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
    >>> from pynbodyext.calculate.bins.images import ImageTransform, Smooth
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


@dataclass(frozen=True)
class PSF(_Masked, ImageTransform, name="psf"):
    """Convolve an image with a Gaussian point-spread function on a regular grid.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    fwhm : scalar or pair
        Full width at half maximum in physical axis units.
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.

    Returns
    -------
    ImageData
        Convolved pixels and the operation history.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    A Gaussian with standard deviation s has FWHM = sqrt(8 ln 2) s.
    The image adapter converts physical widths to pixel widths. Verify
    sampling and mask support before comparing morphologies.

    Examples
    --------
    >>> from pynbodyext.calculate import PSF
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[1., 0.], [0., 3.]])
    >>> assert PSF(fwhm=1.).apply(image).data.shape == (2, 2)
    """
    fwhm: ImageWidth
    mask: MaskLike = None

    def process(self, value: ImageData) -> ImageData:
        """Convolve the image with a Gaussian point-spread function of the specified FWHM."""
        return value.psf(fwhm=self.fwhm, mask=self.mask)


@dataclass(frozen=True)
class Smooth(_Masked, ImageTransform, name="smooth"):
    """Apply Gaussian smoothing with reflected boundaries to an oriented image.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    sigma : scalar or pair
        Gaussian standard deviation in physical axis units.
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.

    Returns
    -------
    ImageData
        Smoothed pixels on the original detector.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    The relative Gaussian weight is exp(-d²/(2 sigma²)) for isotropic
    width. Sigma denotes the width of the kernel, not a target final PSF.

    Examples
    --------
    >>> from pynbodyext.calculate import Smooth
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[1., 0.], [0., 3.]])
    >>> assert Smooth(sigma=1.).apply(image).data.shape == (2, 2)
    """
    sigma: ImageWidth
    mask: MaskLike = None

    def process(self, value: ImageData) -> ImageData:
        """Smooth the measured image with a Gaussian kernel and reflected boundaries."""
        return value.smooth(sigma=self.sigma, mask=self.mask)


@dataclass(frozen=True)
class Noise(_Masked, ImageTransform, name="noise"):
    """Add a reproducible Gaussian perturbation to a measured image.

    Use apply(image) on a measured ImageData or bind this operation to
    an ImagePlan before running the particle calculation.

    Parameters
    ----------
    sigma : float
        Noise standard deviation in pixel value units.
    seed : int
        Nonnegative seed stored in the recipe.
    mask : array-like of bool, optional
        True selects pixels in image order [row=y, column=x]. A supplied mask is copied.

    Returns
    -------
    ImageData
        Noisy values with the measured geometry.

    See Also
    --------
    ImagePlan : Bind operations to a 2-D field via its image property.
    pynbodyext.imaging.image.as_image : Normalize array orientation.

    Notes
    -----
    The additive model is I' = I + epsilon with epsilon drawn from
    N(0, sigma²). Reusing the seed repeats the realization for identical
    inputs. This model does not simulate photon counts.

    Examples
    --------
    >>> from pynbodyext.calculate import Noise
    >>> from pynbodyext.imaging.image import as_image
    >>> image = as_image([[1., 0.], [0., 3.]])
    >>> import numpy as np
    >>> noise = Noise(sigma=0.1, seed=12)
    >>> np.testing.assert_array_equal(noise.apply(image).data, noise.apply(image).data)
    """
    sigma: float
    seed: int
    mask: MaskLike = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Supply a nonnegative integer seed")

    def process(self, value: ImageData) -> ImageData:
        """Add seeded Gaussian noise to the selected image pixels."""
        return value.noise(sigma=self.sigma, seed=self.seed, mask=self.mask)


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
    >>> image = as_image([[0., 0.], [0., 2.]])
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
    >>> image = as_image([[1., 0.], [0., 3.]])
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
    >>> from pynbodyext.calculate.bins.images import ImageClumps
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
    >>> from pynbodyext.calculate.bins.images import Isophote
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


def projection_image(result: Mapping[str, Any], field: str, *, band: str | None = None) -> ImageData:
    """Read a named map in bin order, retaining physical pixel edges."""
    legacy = {"x_axis", "y_axis", "x_edges", "y_edges"}
    if legacy <= result.keys():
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
    elif not legacy.intersection(result) and len(result.get("axes", ())) == 2 and len(result.get("edges", ())) == 2:
        horizontal, vertical = result["axes"]
        x, y = result["edges"]
    else:
        raise ValueError("An image requires a two-dimensional projected grid.")
    values = result[field] if band is None else result["bands"][band][field]
    if np.ndim(values) != 2:
        raise ValueError(f"{field!r} is not a projection map.")
    data = np.asarray(values)
    unit = getattr(values, "units", None)
    if np.ma.isMaskedArray(values):
        data = np.where(np.ma.getmaskarray(values), np.nan, data)
        if unit is None:
            unit = getattr(values.data, "units", None)
    return image_type()(
        data=data.T,
        x_edges=np.asarray(x),
        y_edges=np.asarray(y),
        x_units=getattr(x, "units", None),
        y_units=getattr(y, "units", None),
        x_label=horizontal,
        y_label=vertical,
        label=field if band is None else f"{band}.{field}",
        units=unit,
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
