"""Bind a projected source model to a measured image or an image calculator."""

from __future__ import annotations

from dataclasses import dataclass

from pynbodyext.calculate.bins.images import (
    ImageData,
    ImagePost,
    PhotometricFit,
    PhotometrySettings,
    image_type,  # noqa: F401 - deferred annotation
    photometric_fit_type,  # noqa: F401 - deferred annotation
)


@dataclass(frozen=True)
class PhotometricDecomposition(PhotometrySettings, ImagePost[PhotometricFit], name="decompose", version=1):
    """Fit PSF-convolved structural components to one calibrated image.

    Parameters
    ----------
    model : str or mapping, optional
        Profile or named component specifications. Presets include sersic,
        disk, bulge+disk and bulge+disk+bar.
    kind : str, optional
        Interpret source fractions as light or mass.
    objective : str, optional
        Auto selects Gaussian with known noise and linear otherwise. Use
        poisson for raw counts or asinh for softened residuals.
    surface_brightness : bool, optional
        True for densities per squared common x-axis unit.
    psf : array, optional
        Odd response kernel normalized before convolution.
    psf_oversample : int, optional
        Kernel samples along each detector pixel axis, one by default.
    mask : array, optional
        True includes the pixel. Typed bins are oriented once.
    variance : scalar or array, optional
        Independent variances in squared pixel units.
    covariance, noise_power : array or mapping, optional
        Fixed Gaussian covariance in row-major image order or periodic
        covariance eigenvalues in FFT order, in squared pixel units.
        Supply one noise description, optionally by band.
    background : scalar or array, optional
        Known additive background in pixel units.
    aperture : array, optional
        True selects pixels for finite flux, independent of the fit mask.
    softening : float, optional
        Positive scale in data units for asinh residuals.
    sky : bool or str, optional
        Add a fitted constant with True or a plane with "plane".
    shared_center : bool, optional
        Tie centres, enabled by default for presets.
    fixed, bounds, ties : mappings, optional
        Qualified parameter names mapped to values, limits or other names.
    order : int, optional
        Quadrature order per dimension outside the refined core.
    starts, seed, max_nfev : int, optional
        Trial count, random seed and nonlinear evaluation budget per trial.
    backend : str, optional
        Auto, joint, projected or projected_jacobian least squares.

    Returns
    -------
    PhotometricFit
        Measured model, residual, source fluxes, fractions and diagnostics
        from apply(image) or the bound calculation's public value.

    Notes
    -----
    A fitted component describes projected light or mass. Inspect residuals
    and degeneracy flags. Use JointPhotometry with a named Pipeline for bands.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import PhotometricDecomposition
    >>> from pynbodyext.imaging.image import ImageData
    >>> op = PhotometricDecomposition("point", fixed={"point.x0": 1.5, "point.y0": 1.5})
    >>> assert op.apply(ImageData(np.eye(3))).params["point.flux"] == 1
    """

    def process(self, value: ImageData) -> PhotometricFit:
        """Fit the detector image with the signed model and response."""
        return self._measure(value)
