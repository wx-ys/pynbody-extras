"""Joint photometric inference on a mapping of measured detector bands."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from pynbodyext.calculate.bins.images import (
    ImageData,
    PhotometricFit,
    PhotometrySettings,
    image_type,  # noqa: F401 - deferred annotation
    photometric_fit_type,  # noqa: F401 - deferred annotation
)
from pynbodyext.calculate.nodes.post import Post


@dataclass(frozen=True)
class JointPhotometry(
    PhotometrySettings, Post[Mapping[str, ImageData], PhotometricFit], name="joint_photometry", version=1
):
    """Share projected component shapes across registered images from a named Pipeline.

    Parameters
    ----------
    model : str or mapping, optional
        Profile or named component specifications. Presets include sersic,
        disk, bulge+disk and bulge+disk+bar.
    kind : str, optional
        Interpret source fractions as light or mass.
    objective : str, optional
        Auto selects Gaussian with variance and linear otherwise. Use
        poisson for raw counts or asinh for softened residuals.
    surface_brightness : bool, optional
        True for densities per squared common x-axis unit.
    psf : array, optional
        Odd response kernel normalized before convolution.
    psf_oversample : int or mapping, optional
        Kernel samples along each detector pixel axis, one by default.
    mask : array, optional
        True includes the pixel. Typed bins are oriented once.
    variance : scalar or array, optional
        Independent variances in squared pixel units.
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
        Auto, projected or joint least squares.

    Returns
    -------
    PhotometricFit
        Shared geometry, per-band fluxes, maps, fractions and joint diagnostics.
        Use apply on a mapping of ImageData or bind a named source calculator.

    Notes
    -----
    Supply common detector settings or mappings by band. Compare images in
    the same sky frame. Pixel edges must agree after physical unit conversion.
    Fitted amplitudes carry a band suffix, for example disk.flux@i.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import JointPhotometry
    >>> from pynbodyext.imaging.image import ImageData
    >>> im = ImageData(np.eye(3))
    >>> op = JointPhotometry("point", fixed={"point.x0": 1.5, "point.y0": 1.5})
    >>> assert op.apply({"g": im, "i": im}).params["point.flux@g"] == 1
    """

    def process(self, value: Mapping[str, ImageData]) -> PhotometricFit:
        """Check the named source before fitting common geometry."""
        if not isinstance(value, Mapping):
            raise TypeError("JointPhotometry expects a mapping of registered images.")
        return self._measure(value)
