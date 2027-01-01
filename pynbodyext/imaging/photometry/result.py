"""Portable fit records and guarded comparison of competing projected structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ._model import by_band
from ._render import render

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbodyext.imaging.image import ImageData

    from ._profiles import Profile


@dataclass(frozen=True)
class BandFit:
    """Store the observed-frame model and source-only fractions in one band.

    Attributes
    ----------
    model, sky, residual : ImageData
        Total prediction, known plus fitted background and data minus prediction.
        Excluded residual pixels are NaN.
    components : dict
        Individual PSF-convolved source images in the same geometry and units.
    valid, aperture : ndarray
        Independent Boolean fitting and integration footprints in image order.
    flux, aperture_flux : dict
        Extrapolated source totals and observed-frame aperture sums in flux_unit.
    fractions, aperture_fractions : dict
        Each component divided by the corresponding sum over sources.
    ratios, aperture_ratios : dict
        B/T, D/T and Bar/T for declared roles. The sky never enters a fraction.
    ratio_stderr, aperture_ratio_stderr : dict
        Local propagated errors. Finite-aperture errors include shape changes.
    component_flags : dict
        Unidentified directions, active bounds, missing response, weak flux
        or nominal break, ring or truncation tips beyond the frame.
    coverage : dict
        Fraction of each unit source recorded on the pixels used for fitting.
    softening : float or None
        Dynamic-range scale for the asinh objective, in pixel units.
    specification : dict
        Fitted component settings suitable for rendering on the reference grid.
    psf : ndarray or None
        Unit-sum response kernel.
    psf_oversample : int
        Samples per detector pixel along each kernel axis.
    noise : dict or None
        Fixed covariance method, determinant in log space, input digest
        and relative residual of a deterministic test solve.
    flux_unit : str or None
        Unit label for the integrated source quantities, when available.

    Notes
    -----
    Apertures include masked pixels unless explicitly restricted. No flux gives
    undefined fractions. A missing role has no entry.

    Examples
    --------
    >>> from pynbodyext.imaging.photometry import BandFit
    >>> assert "aperture_flux" in BandFit.__annotations__
    """

    model: ImageData
    sky: ImageData
    residual: ImageData
    components: dict[str, ImageData]
    valid: np.ndarray
    aperture: np.ndarray
    flux: dict[str, float]
    aperture_flux: dict[str, float]
    fractions: dict[str, float]
    aperture_fractions: dict[str, float]
    ratios: dict[str, float]
    aperture_ratios: dict[str, float]
    ratio_stderr: dict[str, float]
    aperture_ratio_stderr: dict[str, float]
    component_flags: dict[str, tuple[str, ...]]
    coverage: dict[str, float]
    specification: dict[str, dict[str, Any]]
    psf: np.ndarray | None
    flux_unit: str | None
    softening: float | None
    psf_oversample: int = 1
    noise: dict[str, Any] | None = None


@dataclass(frozen=True, repr=False)
class PhotometricFit:
    """Report projected photometry, independent parameter errors and trial stability.

    Attributes
    ----------
    params, stderr : dict
        Physical coordinates and local errors, expanded through ties. Fixed
        coordinates have zero error. Invalid estimates have NaN errors.
    names : tuple
        Independent parameter order for covariance and correlation.
    fixed, ties, bounds : dict
        Pinned roots, parameter aliases and effective free-parameter limits.
    bands : dict
        BandFit by input name. A single ImageData uses the empty key.
    score, dof, n_pixels : numbers
        Sum of squared residuals in objective space, nominal residual degrees
        of freedom and total included pixel count.
    log_likelihood, aic, aicc, bic : float or None
        Fixed-covariance Gaussian or independent Poisson diagnostics. The conventional
        AICc adjustment is undefined unless n_pixels exceeds len(names) + 1.
    flags, at_bound, unidentified : tuple
        Review warnings, roots at an active limit and names affected by
        numerically singular directions, including tied aliases.
    trials, best, start_scatter : records
        Starts, final values and role ratios, termination messages, selected
        trial index and scatter over successful trials with defined values.
    kind, objective, backend : str
        Declared mass or light interpretation, objective and optimization path.
    rank, condition : numbers
        Numerical rank and condition number of the scaled full Jacobian.
        With uncertainty_unavailable, rank zero means no free direction
        could be certified and the fitted score remains available.

    Notes
    -----
    Use the singular-band convenience attributes only for one band. Geometry
    uses coordinate_unit, angles use degrees. Uncertainty excludes model choice,
    registration, PSF and noise systematics. A good fit cannot identify an orbit family.

    Examples
    --------
    >>> from pynbodyext.imaging.photometry import fit
    >>> from pynbodyext.imaging.image import ImageData
    >>> import numpy as np
    >>> result = fit(ImageData(np.eye(5)), "point", fixed={"point.x0": 2.5, "point.y0": 2.5})
    >>> assert result.success and result.model.shape == (5, 5)
    """

    _viz_kind: ClassVar[str] = "photometric_fit_v1"
    bands: dict[str, BandFit]
    kind: str
    coordinate_unit: str | None
    surface_brightness: bool
    order: int
    names: tuple[str, ...]
    fixed: dict[str, float]
    ties: dict[str, str]
    bounds: dict[str, tuple[float, float]]
    params: dict[str, float]
    stderr: dict[str, float]
    covariance: np.ndarray
    correlation: np.ndarray
    objective: str
    backend: str
    success: bool
    score: float
    dof: int
    n_pixels: int
    log_likelihood: float | None
    aic: float | None
    bic: float | None
    rank: int
    condition: float
    flags: tuple[str, ...]
    at_bound: tuple[str, ...]
    unidentified: tuple[str, ...]
    trials: tuple[dict[str, Any], ...]
    best: int
    start_scatter: dict[str, float]
    fingerprint: str

    def __repr__(self) -> str:
        return (
            f"PhotometricFit(kind={self.kind!r}, bands={tuple(self.bands)!r}, success={self.success}, "
            f"score={self.score:.6g}, dof={self.dof}, flags={self.flags!r})"
        )

    def _small_sample_penalty(self) -> float | None:
        k = len(self.names)
        if self.aic is None or self.n_pixels <= k + 1:
            return None
        return 2 * k * (k + 1) / (self.n_pixels - k - 1)

    @property
    def aicc(self) -> float | None:
        """Conventional regression AICc, a heuristic for general nonlinear or count models."""
        penalty = self._small_sample_penalty()
        return None if self.aic is None or penalty is None else self.aic + penalty

    @property
    def band(self) -> BandFit:
        """Access the only band, requiring an explicit name for a joint fit."""
        if len(self.bands) != 1:
            raise ValueError("Select a band through result.bands[name].")
        return next(iter(self.bands.values()))

    @property
    def model(self) -> ImageData:
        """Return the total prediction for a single image."""
        return self.band.model

    @property
    def residual(self) -> ImageData:
        """Return the masked data minus model for a single image."""
        return self.band.residual

    @property
    def components(self) -> dict[str, ImageData]:
        """Return the individual convolved sources for a single image."""
        return self.band.components

    @property
    def ratios(self) -> dict[str, float]:
        """Return the extrapolated role fractions for a single image."""
        return self.band.ratios

    def render(self, band: str | None = None, *, profiles: Mapping[str, Profile] | None = None) -> ImageData:
        """Recompute one prediction from saved components without refitting.

        Specify a band for joint fits. Supply the original `profiles` for
        custom laws. Shared geometry and areas use the first band's grid.
        Bare numeric fluxes and sky values already use the chosen band's
        calibration in that grid. Return its original axes, units and history.
        """
        chosen = self.band if band is None else self.bands[band]
        reference = self.bands[min(self.bands)].model
        computed = render(
            reference,
            chosen.specification,
            psf=chosen.psf,
            psf_oversample=chosen.psf_oversample,
            background=chosen.sky.data,
            surface_brightness=self.surface_brightness,
            order=self.order,
            profiles=profiles,
        )
        return chosen.model.with_data(computed.data)

    def summary(self) -> dict[str, Any]:
        """Flatten estimates, errors and ratios into one row for catalogue analysis."""
        row: dict[str, Any] = {
            k: getattr(self, k) for k in ("success", "kind", "objective", "score", "dof", "aic", "aicc", "bic", "flags")
        }
        row.update(rank=self.rank, condition=self.condition, at_bound=self.at_bound, unidentified=self.unidentified)

        def add(fields: Mapping[str, Any]) -> None:
            for name, value in fields.items():
                if name in row:
                    raise ValueError(
                        f"Ambiguous catalogue column {name!r}. Use the structured fit or rename a component."
                    )
                row[name] = value

        add(self.params)
        add({f"scatter.{k}": v for k, v in self.start_scatter.items()})
        add({f"error.{k}": v for k, v in self.stderr.items()})
        for band, record in self.bands.items():
            add({by_band(k, band): v for k, v in record.ratios.items()})
            add({by_band(f"coverage.{k}", band): v for k, v in record.coverage.items()})
            add({by_band(f"flags.{k}", band): v for k, v in record.component_flags.items()})
            add({by_band(f"aperture.{k}", band): v for k, v in record.aperture_ratios.items()})
            add({by_band(f"error.{k}", band): v for k, v in record.ratio_stderr.items()})
            add({by_band(f"error.aperture.{k}", band): v for k, v in record.aperture_ratio_stderr.items()})
        return row

    def to_dict(self) -> dict[str, Any]:
        """Expose the portable payload for the trusted visual-value codec."""
        bands = {k: vars(v).copy() for k, v in self.bands.items()}
        for band in bands.values():
            # Independent fits share the original v1 key and its exact field set.
            if band["noise"] is None:
                del band["noise"]
        return {**vars(self), "bands": bands}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhotometricFit:
        """Restore a fit without importing an optimizer plugin or evaluating a recipe."""
        bands = {k: BandFit(**value) for k, value in data["bands"].items()}
        fit = cls(**{**data, "bands": bands})
        n = len(fit.names)
        if not bands or any(m.shape != (n, n) for m in (fit.covariance, fit.correlation)):
            raise ValueError("Invalid stored photometry axes.")
        for b in bands.values():
            if (
                b.valid.shape != b.model.shape
                or b.aperture.shape != b.model.shape
                or any(a.shape != b.model.shape for a in (b.sky, b.residual, *b.components.values()))
            ):
                raise ValueError("Inconsistent stored photometric image shapes.")
        return fit


def compare(reference: PhotometricFit, candidate: PhotometricFit) -> dict[str, Any]:
    """Compare converged fits of the same pixels under one observation model.

    Parameters
    ----------
    reference, candidate : PhotometricFit
        Fits with matching data, selection, response, known background and noise.

    Returns
    -------
    dict
        Candidate minus reference score and, for likelihood fits, AIC and BIC.
        AICc differences require a positive correction denominator for each
        model. The flags from both fits remain visible.

    Notes
    -----
    A negative difference favours the candidate on that metric. Boundary and
    singular models violate regular information-criterion assumptions.
    Inspect residuals and perform injection tests before interpreting a component.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import fit, compare
    >>> r = fit(ImageData(np.eye(5)), "point", fixed={"point.x0": 2.5, "point.y0": 2.5})
    >>> assert compare(r, r)["delta_score"] == 0
    """
    if not (reference.success and candidate.success):
        raise ValueError("Compare converged fits only.")
    if reference.fingerprint != candidate.fingerprint or reference.objective == "custom":
        raise ValueError("Fit comparison requires the same data, mask, response and built-in objective.")
    delta = candidate.score - reference.score
    dk = len(candidate.names) - len(reference.names)
    left, right = reference._small_sample_penalty(), candidate._small_sample_penalty()
    return {
        "delta_score": delta,
        "delta_aic": None if reference.aic is None else delta + 2 * dk,
        "delta_aicc": None if left is None or right is None else delta + 2 * dk + (right - left),
        "delta_bic": None if reference.bic is None else delta + dk * np.log(reference.n_pixels),
        "flags": tuple(sorted(set(reference.flags + candidate.flags))),
    }
