"""Public entry point for single-image and co-registered multi-band fits."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._data import initial, prepare
from ._measure import measure
from ._model import components
from ._parameters import Parameters, sky_terms
from ._solve import Problem, solve
from ._units import Calibration

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from pynbodyext.imaging.image import ImageData

    from ._data import Objective
    from ._model import Model
    from ._profiles import Profile
    from .result import PhotometricFit


def fit(
    image: ImageData | Mapping[str, ImageData],
    model: Model = "sersic",
    *,
    kind: str = "auto",
    objective: Objective = "auto",
    surface_brightness: bool | None = None,
    psf: Any = None,
    psf_oversample: int | Mapping[str, int] = 1,
    mask: Any = None,
    variance: Any = None,
    covariance: Any = None,
    noise_power: Any = None,
    background: Any = 0.0,
    aperture: Any = None,
    softening: Any = None,
    sky: bool | str = False,
    shared_center: bool | None = None,
    fixed: Mapping[str, Any] | None = None,
    bounds: Mapping[str, tuple[Any, Any]] | None = None,
    ties: Mapping[str, str] | None = None,
    order: int = 2,
    starts: int = 1,
    seed: int = 0,
    max_nfev: int = 150,
    backend: str | Callable[..., Any] = "auto",
    profiles: Mapping[str, Profile] | None = None,
) -> PhotometricFit:
    """Fit overlapping two-dimensional components to one image or registered linear bands.

    Parameters
    ----------
    image : ImageData or mapping
        Image, MultibandImage or named images in a common detector frame.
        For named images, supply common settings or one per band for psf,
        mask, variance, covariance, noise_power, background, aperture and softening.
    model : str or mapping, optional
        A profile, disk, bulge+disk, bulge+disk+bar, or named component
        specifications. Supplied numeric values initialize the fit.
    kind : {"auto", "light", "mass"}, optional
        Auto recognizes physical mass units and otherwise assumes light.
        Use mass for unlabelled mass maps. Mass excludes Poisson statistics.
    objective : str or callable, optional
        Auto chooses Gaussian for a known noise metric and linear otherwise.
        Use poisson for raw counts, asinh for a softened dynamic range,
        or a direct callable returning residuals from model and data vectors.
    surface_brightness : bool, optional
        True for averages per squared common x unit. Auto for labelled mass
        density, otherwise defaults to pixel sums.
    psf : array, optional
        Odd nonnegative kernel. Omit for an unblurred model.
    psf_oversample : int or mapping, optional
        Samples per detector pixel along each PSF axis. Supply a finer kernel
        for values above one. Each band may use its own sampling.
    mask : array, optional
        True includes the pixel. Nonfinite pixels are excluded independently.
    variance : scalar or map, optional
        Positive independent variance in squared data units.
    covariance : array or mapping, optional
        Fixed Gaussian covariance on the full flattened image in row-major
        order. The Cholesky factor uses only the valid submatrix.
    noise_power : array or mapping, optional
        Fixed stationary covariance eigenvalues on the full unshifted FFT
        grid with periodic boundaries. Use one of variance, covariance and
        noise_power, in squared data units. Bands are independent.
    background : scalar or map, optional
        Known additive background in input units, included in the model.
    aperture : array, optional
        True includes a pixel for finite source fluxes, default full detector.
    softening : float, optional
        Positive scale for asinh residuals in image units.
    sky : bool or str, optional
        Fit a constant with True or a tilted plane with "plane".
    shared_center : bool, optional
        Tie component centres. Enabled by default for preset models.
    fixed : mapping, optional
        Pin names such as disk.h to a number or a compatible quantity.
    bounds : mapping, optional
        Intersect parameter domains with (low, high) pairs. None keeps a limit.
    ties : mapping, optional
        Identify each key with another qualified parameter name.
    order : int, optional
        Outer pixel quadrature order per axis, default two.
    starts, seed, max_nfev : int, optional
        Trial count, random seed and nonlinear evaluation limit per trial.
    backend : str or callable, optional
        Auto uses projected least squares for linear or Gaussian residuals
        and joint optimization otherwise. ``projected_jacobian`` adds a
        semi-analytic derivative for projected fits. A direct solver accepts a residual
        function, scaled initial vector, bounds and max_nfev.
    profiles : mapping, optional
        Additional radial Profile definitions for direct use.

    Returns
    -------
    PhotometricFit
        Maps, fluxes, statistics, trial solutions and local error diagnostics.

    Notes
    -----
    The alphabetically first band fixes the shared coordinate units. Band
    amplitudes use names like disk.flux@r. Count each free parameter once.
    Inspect flags and variation with model choice before interpreting a ratio.
    Angles are degrees from positive x towards positive y.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import fit, render
    >>> im = render(ImageData(np.zeros((21, 31))), {"disk": dict(profile="exponential", h=3, q=0.6)})
    >>> f = fit(im, "disk", kind="mass")
    >>> assert f.success and np.isclose(f.params["disk.h"], 3)
    """
    bands, kind = prepare(
        image,
        kind=kind,
        objective=objective,
        mask=mask,
        psf=psf,
        psf_oversample=psf_oversample,
        variance=variance,
        covariance=covariance,
        noise_power=noise_power,
        background=background,
        aperture=aperture,
        surface_brightness=surface_brightness,
        order=order,
        softening=softening,
    )
    sky_specs = sky_terms(sky, bands)
    guess = initial(bands, bool(sky))
    convert = Calibration({b.name: b.image for b in bands}, bands[0].grid.surface_brightness)
    parts, limits = components(model, bands[0].grid, convert, profiles, guess)
    shared = isinstance(model, str) if shared_center is None else shared_center
    parameters = Parameters.create(parts, limits | sky_specs, bands, guess, shared, ties, fixed, bounds, convert)
    problem = Problem(bands, parts, parameters, accelerated=backend == "projected_jacobian")
    solution = solve(problem, starts, seed, max_nfev, backend, model == "bulge+disk+bar")
    return measure(problem, solution, kind)
