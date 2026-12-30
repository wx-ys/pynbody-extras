"""Joint photometric inference on a mapping of measured detector bands."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import KW_ONLY, dataclass, field
from typing import Any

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
        Auto selects Gaussian with known noise and linear otherwise. Use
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


@dataclass(frozen=True)
class PhotometricCalibration(Post[Mapping[str, Any], dict[str, Any]], name="photometric_calibration", version=1):
    """Calibrate competing image fits on a named Pipeline of observations and controls.

    Parameters
    ----------
    models : mapping
        Candidate names mapped to model specifications for fit.
    reference : str or sequence of str, optional
        Labels without the component. Re-select among these on every image.
    settings : mapping, optional
        Shared detector and fit settings, including the known noise and PSF.
    options : mapping, optional
        Overrides for individual candidates, including fixed values,
        limits, ties, starts and named backends.
    train, draws : int, optional
        Number of training controls and independent test draws per arm.
    alpha, confidence, level : float, optional
        Target false-positive probability, confidence for rates and threshold,
        and nominal probability of local parameter intervals.
    seed, fit_seed : int, optional
        Simulation and optimizer seeds.
    statistic : str, optional
        Improvement in score, aic, aicc or bic.
    truth : mapping, optional
        Known projected parameters for the alternative injection.

    Returns
    -------
    dict
        All measured fits, training statistics, independent calibration
        outcomes and interval summaries in portable form.

    Notes
    -----
    Supply observed and optionally null and alternative as named Pipeline
    inputs. Add validation_null for separate test controls. Each contains
    one image or registered bands. All inputs except observed
    supply detector means including PSF and sky. Omitting null uses a
    conditional plug-in approximation. For custom recipes use calibrate
    on measured images directly.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import PhotometricCalibration
    >>> from pynbodyext.imaging.image import ImageData
    >>> image = ImageData(np.array([[6.0, 2.0, 2.0]]))
    >>> job = PhotometricCalibration(
    ...     {"null": "point", "sky": "point"},
    ...     settings={"variance": 1, "fixed": {"point.x0": 0.5, "point.y0": 0.5}},
    ...     options={"sky": {"sky": True}},
    ...     train=19,
    ...     draws=2,
    ... )
    >>> assert job.apply({"observed": image})["null"]["detections"]["total"] == 2
    """

    models: dict[str, Any]
    _: KW_ONLY
    reference: str | Sequence[str] = "null"
    settings: dict[str, Any] = field(default_factory=dict)
    options: dict[str, dict[str, Any]] | None = None
    train: int = 199
    draws: int = 100
    alpha: float = 0.05
    confidence: float = 0.95
    level: float = 0.95
    seed: int = 0
    fit_seed: int = 0
    statistic: str = "score"
    truth: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.reference, str):
            object.__setattr__(self, "reference", tuple(self.reference))
        if not isinstance(self.statistic, str):
            raise TypeError("Use a named statistic in a replayable calibration.")
        for options in (self.options or {}).values():
            if "profiles" in options or not isinstance(options.get("backend", "auto"), str):
                raise TypeError("Use named profiles and backends in a replayable calibration.")
        for key in ("models", "options", "truth"):
            object.__setattr__(self, key, deepcopy(getattr(self, key)))
        if {"model", "seed"}.intersection(self.settings):
            raise ValueError("Specify models and fit_seed directly on PhotometricCalibration.")
        signed = PhotometrySettings(**self.settings)._arguments(restore=False)
        object.__setattr__(self, "settings", {k: signed[k] for k in self.settings})

    def process(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Calibrate on registered input means and retain summaries for each draw."""
        from pynbodyext.imaging.photometry import Injection, calibrate

        if (
            not isinstance(value, Mapping)
            or "observed" not in value
            or value.keys() - {"observed", "null", "alternative", "validation_null"}
        ):
            raise ValueError("Supply observed and optional null and alternative detector inputs.")
        alternative = value.get("alternative")
        if self.truth is not None:
            if alternative is None:
                raise ValueError("Supply an alternative detector mean with truth.")
            alternative = Injection(alternative, self.truth)
        settings = PhotometrySettings(**self.settings)._arguments(restore=True)
        return calibrate(
            value["observed"],
            self.models,
            null=value.get("null"),
            validation_null=value.get("validation_null"),
            alternative=alternative,
            reference=self.reference,
            options=self.options,
            train=self.train,
            draws=self.draws,
            statistic=self.statistic,
            alpha=self.alpha,
            seed=self.seed,
            fit_seed=self.fit_seed,
            confidence=self.confidence,
            level=self.level,
            **{k: settings[k] for k in self.settings},
        ).to_dict()
