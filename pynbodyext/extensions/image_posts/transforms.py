"""Image-preserving PSF, smoothing and noise operations."""

from __future__ import annotations

from dataclasses import dataclass

from pynbodyext.calculate.bins.images import (
    ImageData,
    ImageTransform,
    MaskLike,
    _mask_type,  # noqa: F401 - resolve MaskLike on inspection
    _Masked,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)
from pynbodyext.util._type import ImageWidth  # noqa: TC001 - public annotations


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
    >>> image = as_image([[1.0, 0.0], [0.0, 3.0]])
    >>> assert PSF(fwhm=1.0).apply(image).data.shape == (2, 2)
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
    >>> image = as_image([[1.0, 0.0], [0.0, 3.0]])
    >>> assert Smooth(sigma=1.0).apply(image).data.shape == (2, 2)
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
    >>> image = as_image([[1.0, 0.0], [0.0, 3.0]])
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
