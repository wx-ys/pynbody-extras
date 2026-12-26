"""Replayable odd-harmonic analysis of an oriented velocity image."""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass

import numpy as np  # noqa: TC002 - ImagePost settings resolve type hints at runtime

from pynbodyext.calculate.bins.images import (
    ImageData,
    ImagePost,
    KinemetryProfile,
    MaskLike,
    _kinemetry_profile_type,  # noqa: F401 - resolve KinemetryProfile on inspection
    _mask_type,  # noqa: F401 - resolve MaskLike on inspection
    _Masked,
    image_type,  # noqa: F401 - resolve ImageData on inspection
)


@dataclass(frozen=True)
class Kinemetry(_Masked, ImagePost[KinemetryProfile], name="kinemetry", version=1):
    """Fit radial kinematic ellipses and measure odd harmonics of the mean LOS velocity.

    Apply to a measured ImageData or bind to an ImagePlan for replay.
    Use a common rest frame and positive velocity for recession. The
    native extension is needed only to measure a new profile.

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
    KinemetryProfile
        Receding PA in degrees, axis ratio q, k1 and k5 in velocity
        units, dimensionless k5_over_k1, signed harmonic coefficients,
        conditional errors and per-radius diagnostics. Failed rings
        retain their original indices. Check valid and stop_code.

    See Also
    --------
    pynbodyext.properties.ProjectedKinematics : Project particle velocities onto an image.
    FitIsophotes : Fit light profiles using the photometric objective.

    Notes
    -----
    Sample uniformly in eccentric anomaly and minimize the norm of A1,
    A3 and B3 at each radius. The final model includes a free constant
    and sine (A) and cosine (B) pairs of order 1, 3 and 5. Each amplitude
    is hypot(A, B). pa_deg points to the receding side from +x towards +y.
    axis_pa_deg is the reference angle for the signed coefficients.
    Error propagation assumes independent pixels or bins at fixed geometry.
    Solid-body rotation cannot constrain q. A large k5/k1 near a reversal
    can reflect the small denominator.

    References
    ----------
    Krajnović et al. (2006), MNRAS 366, 787, sections 3 and 4.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.calculate import Kinemetry
    >>> from pynbodyext.imaging.image import ImageData
    >>> y, x = np.indices((81, 81)) - 40
    >>> velocity = ImageData(5 + 2 * x, units="km s^-1")
    >>> profile = Kinemetry([12, 24], q=1, pa_deg=0).apply(velocity)
    >>> np.testing.assert_allclose(profile.k1, [24, 48])
    """

    sma: float | tuple[float, ...] | list[float] | np.ndarray | None = None
    _: KW_ONLY
    x0: float | None = None
    y0: float | None = None
    pa_deg: float | None = None
    q: float | None = None
    q_bounds: tuple[float, float] = (0.2, 1.0)
    n_samples: int | None = None
    min_coverage: float = 0.75
    min_k1: float = 0.0
    mask: MaskLike = None
    error: np.typing.ArrayLike | None = None
    error_bins: np.typing.ArrayLike | None = None

    def __post_init__(self) -> None:
        from pynbodyext.imaging.image import as_image
        from pynbodyext.imaging.image._ellipse import _number
        from pynbodyext.imaging.image._kinemetry import (
            error_labels,
            error_map,
            fit_controls,
            ratio_bounds,
            semimajor_axes,
        )

        super().__post_init__()
        object.__setattr__(self, "sma", semimajor_axes(self.sma))
        object.__setattr__(self, "q_bounds", ratio_bounds(self.q_bounds))
        for name in ("x0", "y0"):
            if (centre := getattr(self, name)) is not None:
                object.__setattr__(self, name, _number(centre, name))
        controls = fit_controls(self.pa_deg, self.q, self.n_samples, self.min_coverage, self.min_k1)
        for name, value in controls._asdict().items():
            object.__setattr__(self, name, value)
        if self.error is not None:
            object.__setattr__(self, "error", error_map(as_image(self.error)))
        if self.error_bins is not None:
            if self.error is None:
                raise ValueError("error_bins requires a velocity error map.")
            object.__setattr__(self, "error_bins", error_labels(as_image(self.error_bins)))

    def process(self, value: ImageData) -> KinemetryProfile:
        """Fit an oriented velocity image with the frozen settings."""
        return value.kinemetry(
            sma=self.sma,
            x0=self.x0,
            y0=self.y0,
            pa_deg=self.pa_deg,
            q=self.q,
            q_bounds=self.q_bounds,
            n_samples=self.n_samples,
            min_coverage=self.min_coverage,
            min_k1=self.min_k1,
            mask=self.mask,
            error=self.error,
            error_bins=self.error_bins,
        )
