"""Common detector sampling and re-fitting for injection and uncertainty experiments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.imaging.image import ImageData, add_noise, add_poisson_noise
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import unit_label_for_storage

from ._covariance import Dense, Periodic, whitening
from ._data import _field, _registered, _selection, detectors
from ._fit import fit
from ._model import in_band

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._model import Model
    from .result import PhotometricFit

Images = ImageData | Mapping[str, ImageData]
Noise = Callable[[Images, np.random.Generator], Images]

_MODEL_SETTINGS = {
    "fixed",
    "bounds",
    "ties",
    "shared_center",
    "starts",
    "seed",
    "max_nfev",
    "backend",
    "sky",
    "profiles",
}


def _unpack(values: dict[str, Any]) -> Any:
    return values[""] if "" in values else values


class Experiment:
    """Keep one observing configuration and a complete set of candidate recipes."""

    def __init__(
        self,
        reference: Images,
        models: Mapping[str, Model],
        options: Mapping[str, Mapping[str, Any]] | None,
        settings: dict[str, Any],
        fit_seed: int,
        noise: Noise | None,
    ) -> None:
        if not isinstance(models, Mapping) or not models or any(not isinstance(key, str) or not key for key in models):
            raise ValueError("Supply a nonempty mapping of candidate names to models.")
        if options is not None and (not isinstance(options, Mapping) or options.keys() - models.keys()):
            raise ValueError("Candidate options must refer to declared models.")
        self.models = models
        self.options = options or {}
        for opts in self.options.values():
            if not isinstance(opts, Mapping) or opts.keys() - _MODEL_SETTINGS:
                raise ValueError(
                    "Use only model constraints, starts, sky, profiles or optimizer settings per candidate."
                )
        self.images = detectors(reference)
        names = tuple(self.images)
        self.noise = noise
        self.objective = settings.get("objective", "auto")
        self.settings = dict(settings, seed=as_integer(fit_seed, "fit_seed", 0))
        self.valid = {}
        self.sigma = {}
        self.metrics: dict[str, Dense | Periodic] = {}
        variance, cov, power = (settings.get(k) for k in ("variance", "covariance", "noise_power"))
        for name, image in self.images.items():
            valid = np.isfinite(image.data) & _selection(in_band(settings.get("mask"), name, names), image)
            if variance is not None:
                var = _field(in_band(variance, name, names), image, "variance")
                valid &= np.isfinite(var)
                if np.any(var[valid] <= 0):
                    raise ValueError("Included Gaussian pixels require positive variance.")
                self.sigma[name] = np.sqrt(np.maximum(0, var))
            if cov is not None or power is not None:
                if cov is not None and power is not None:
                    raise ValueError("Choose either covariance or noise_power.")
                self.metrics[name] = whitening(image, valid, in_band(cov, name, names), in_band(power, name, names))
            self.valid[name] = valid
        # Preserve holes in the original detector, even though a model is
        # defined there. Share the factor only within this experiment.
        self.settings["mask"] = _unpack(self.valid)
        if self.metrics:
            self.settings.update(covariance=_unpack(self.metrics), noise_power=None)

    def _check(self, value: Images) -> dict[str, ImageData]:
        images = detectors(value)
        if images.keys() != self.images.keys():
            raise ValueError("Use the same detector bands for every draw.")
        for key, image in images.items():
            reference = self.images[key]
            if image is not reference:
                _registered(image, reference)
                if (
                    unit_label_for_storage(image.units) != unit_label_for_storage(reference.units)
                    or unit_label_for_storage(image.x_units) != unit_label_for_storage(reference.x_units)
                    or image.conversion_context != reference.conversion_context
                ):
                    raise ValueError("Use the same pixel and geometry units and conversion context for every draw.")
                if not np.all(np.isfinite(image.data[self.valid[key]])):
                    raise ValueError("Every draw must cover the original valid pixels.")
        return images

    def sample(self, expected: Images, rng: np.random.Generator, seed: int, index: int) -> Images:
        """Realize the complete detector mean once, before any candidate is fitted."""
        images = self._check(expected)
        if self.noise is not None:
            return self.noise(expected, rng)
        observed = {}
        for name, image in images.items():
            mask = self.valid[name]
            if self.objective == "poisson":
                data = add_poisson_noise(image.data, mask=mask, rng=rng)
            elif self.metrics:
                data = np.asarray(image.data, dtype=float).copy()
                data[mask] += self.metrics[name].sample(rng)
            elif self.sigma:
                data = add_noise(image.data, sigma=self.sigma[name], rng=rng)
            else:
                raise ValueError(
                    "Recovery requires Gaussian variance, covariance, noise_power, Poisson counts or noise."
                )
            observed[name] = image._derived(data, "photometric_draw", {"seed": seed, "index": index})
        return _unpack(observed)

    def fits(self, observed: Images) -> dict[str, PhotometricFit]:
        """Refit every declared candidate on the same realization."""
        self._check(observed)
        return {
            label: fit(observed, model, **{**self.settings, **self.options.get(label, {})})
            for label, model in self.models.items()
        }


def recover(
    expectation: ImageData | Mapping[str, ImageData],
    models: Mapping[str, Model],
    *,
    draws: int = 1,
    seed: int = 0,
    variance: Any = None,
    objective: str = "auto",
    covariance: Any = None,
    noise_power: Any = None,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    fit_seed: int | None = None,
    noise: Noise | None = None,
    **settings: Any,
) -> Iterator[dict[str, PhotometricFit]]:
    """Fit all candidate models to each common noisy realization of a known expectation.

    Parameters
    ----------
    expectation : ImageData or mapping
        Noiseless observed pixels including PSF and background. Use render at
        higher order for a known injection, a calibrated mock, or a previous
        fit's total model for a conditional parametric bootstrap.
    models : mapping
        Candidate names and model specifications for fit.
    draws : int, optional
        Number of independent realizations. Results are streamed per draw.
    seed : int, optional
        Fix the noise stream and repeat the same optimizer starts across draws.
    variance : scalar, image or mapping, optional
        Known independent Gaussian variance in squared input units.
    objective : str, optional
        Choose poisson for raw expected counts or supply Gaussian variance.
    covariance, noise_power : array or mapping, optional
        Fixed Gaussian covariance or periodic eigenvalues as in fit.
    options : mapping, optional
        Per-candidate constraints, starts, seeds, sky, profiles or optimizer
        overrides. Each supplied setting replaces the corresponding common setting.
    fit_seed : int, optional
        Fixed optimizer seed, defaulting to seed for backward compatibility.
    noise : callable, optional
        Return a detector realization from (expectation, rng). Replaces the
        default draw without changing the noise assumptions used for fitting.
    **settings : keyword arguments
        Shared fit settings. Pass the same PSF and known background used to
        make the expectation. These act on the fitted model only.

    Yields
    ------
    dict
        One PhotometricFit per candidate on identical noisy pixels. Check
        convergence and retain failed trials when estimating selection bias.

    Notes
    -----
    Repeat for different projections, PSFs, depths or injected light ratios.
    Count sampling includes the supplied background. No extra image smoothing
    or sky subtraction is applied. Scatter is conditional on the input model.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import recover
    >>> expected = ImageData(np.array([[20.0]]))
    >>> trials = recover(
    ...     expected, {"star": "point"}, objective="poisson", fixed={"point.x0": 0.5, "point.y0": 0.5}, draws=2
    ... )
    >>> assert len([t["star"].params["point.flux"] for t in trials]) == 2
    """
    settings.update(variance=variance, objective=objective, covariance=covariance, noise_power=noise_power)
    experiment = Experiment(expectation, models, options, settings, seed if fit_seed is None else fit_seed, noise)
    rng = np.random.default_rng(as_integer(seed, "seed", 0))
    for index in range(as_integer(draws, "draws")):
        yield experiment.fits(experiment.sample(expectation, rng, seed, index))


def prediction(result: PhotometricFit) -> Images:
    """Use the fitted detector mean including known and fitted background."""
    return _unpack({name: band.model for name, band in result.bands.items()})


def repeated(run: Callable[[int], Any], count: int, workers: int) -> Iterator[Any]:
    """Limit the number of pending draws and yield in seed order."""
    if workers == 1:
        yield from map(run, range(count))
        return
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, count, 2 * workers):
            yield from pool.map(run, range(start, min(count, start + 2 * workers)))


def accepted(result: PhotometricFit, accept: Callable[[PhotometricFit], bool] | None) -> bool:
    """Apply additional cuts only to solver successes."""
    return result.success and (accept is None or bool(accept(result)))
