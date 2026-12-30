"""Conditional parametric bootstrap of projected detector parameters and ratios."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.util._integers import as_integer

from ._model import by_band, number
from ._statistics import ordered, probability
from .experiments import Experiment, accepted, prediction, repeated

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._model import Model
    from .experiments import Images, Noise
    from .result import PhotometricFit


@dataclass(frozen=True)
class Interval:
    """Percentile interval conditional on estimable draws, plus missing-draw bounds.

    An endpoint of the envelope can be infinite. Bias is the mean fitted
    displacement from the original estimate. Angles are unwrapped locally
    in degrees about the original estimate.

    Notes
    -----
    The interval brackets central empirical ranks. The envelope also
    places every missing draw in the lower or upper tail in turn.
    The core is the intersection of all such intervals, or None if empty.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import bootstrap
    >>> report = bootstrap(
    ...     ImageData(np.array([[20.0, 0.0]])),
    ...     "point",
    ...     variance=1,
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     draws=19,
    ...     level=0.9,
    ... )
    >>> bounds = report.intervals["point.flux"]
    >>> assert bounds.n == bounds.total and bounds.interval == bounds.envelope
    """

    estimate: float
    n: int
    total: int
    bias: float | None
    stderr: float | None
    interval: tuple[float, float] | None
    envelope: tuple[float, float]
    core: tuple[float, float] | None

    def contains(self, truth: float) -> bool | None:
        """Return coverage under every assignment of missing draws, or None if ambiguous.

        Supply truth in the fitted units. For position angles, first unwrap it
        around the original estimate with the period of the fitted model.
        """
        truth = number(truth, "truth")
        if self.core is not None and self.core[0] <= truth <= self.core[1]:
            return True
        if truth < self.envelope[0] or truth > self.envelope[1]:
            return False
        return None


@dataclass(frozen=True)
class Bootstrap:
    """Keep the measured fit, percentile intervals and failed replicate indices.

    Notes
    -----
    Indices start at zero. Individual parameters can have fewer estimates
    than the number of accepted fits if a direction is unidentified.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import bootstrap
    >>> report = bootstrap(
    ...     ImageData(np.array([[20.0, 0.0]])),
    ...     "point",
    ...     variance=1,
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     draws=19,
    ...     level=0.9,
    ... )
    >>> assert report.fit.success and not report.failed
    """

    fit: PhotometricFit
    intervals: dict[str, Interval]
    failed: tuple[int, ...]
    level: float
    seed: int
    fit_seed: int


def _period(result: PhotometricFit, key: str) -> int:
    """Any odd harmonic on a linked component distinguishes opposite directions."""
    root = result.ties.get(key, key)
    for component, spec in next(iter(result.bands.values())).specification.items():
        pa = component + ".pa"
        if result.ties.get(pa, pa) == root and any(m % 2 and amplitude for m, amplitude, _ in spec.get("fourier", ())):
            return 360
    return 180


def displacement(result: PhotometricFit, key: str, estimate: float, target: float) -> float:
    offset = estimate - target
    if key.endswith(".pa"):
        period = _period(result, key)
        offset = (offset + period / 2) % period - period / 2
    return float(offset)


def estimates(result: PhotometricFit) -> dict[str, float]:
    values = result.params.copy()
    for band, fit in result.bands.items():
        # An arbitrary split of coincident columns can give exactly the
        # same fraction on every refit. Withhold affected ratios even if
        # that split is finite. Aperture fluxes also depend on geometry.
        missing_flux = any(by_band(k + ".flux", band) in result.unidentified for k in fit.flux)
        missing_shape = any("unidentified" in flags for flags in fit.component_flags.values())
        values.update({by_band(k, band): np.nan if missing_flux else v for k, v in fit.ratios.items()})
        values.update(
            {by_band("aperture." + k, band): np.nan if missing_shape else v for k, v in fit.aperture_ratios.items()}
        )
    return values


def _interval(values: list[float], estimate: float, total: int, level: float) -> Interval:
    ordered_values = np.sort(values)
    n = len(values)
    tail = (1 - Decimal(str(level))) / 2
    # Nearest ranks bracketing both tails of the empirical CDF. Missing
    # values can occupy either end of the full ordered sample.
    trim = int(total * tail)
    low = ordered(ordered_values, 1 + trim - (total - n))
    high = ordered(ordered_values, total - trim)
    # Even crossed ranks can bracket a common point when estimates tie,
    # e.g. many bounded refits return exactly zero flux.
    latest_low = ordered(ordered_values, 1 + trim)
    earliest_high = ordered(ordered_values, n - trim)
    core = (latest_low, earliest_high) if latest_low <= earliest_high else None
    pair = None
    if n:
        trim = int(n * tail)
        pair = (float(ordered_values[trim]), float(ordered_values[n - trim - 1]))
    return Interval(
        estimate,
        n,
        total,
        float(np.mean(ordered_values - estimate)) if n else None,
        float(np.std(ordered_values, ddof=1)) if n > 1 else None,
        pair,
        (low, high),
        core,
    )


def _refit(
    experiment: Experiment,
    label: str,
    measured: PhotometricFit,
    *,
    draws: int,
    seed: int,
    level: float,
    accept: Callable[[PhotometricFit], bool] | None,
    workers: int,
) -> Bootstrap:
    expected = prediction(measured)
    origin = estimates(measured)
    samples: dict[str, list[float]] = {k: [] for k in origin}
    failed = []

    def run(i: int) -> dict[str, float] | None:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(3, i)))
        observed = experiment.sample(expected, rng, seed, i)
        fit = experiment.fits(observed)[label]
        if not accepted(fit, accept):
            return None
        return {
            k: origin[k] + displacement(measured, k, v, origin[k])
            for k, v in estimates(fit).items()
            if np.isfinite(v)
            and np.isfinite(origin[k])
            and k not in fit.unidentified
            and k not in measured.unidentified
        }

    for i, row in enumerate(repeated(run, draws, workers)):
        if row is None:
            failed.append(i)
            continue
        for key, value in row.items():
            samples[key].append(value)
    intervals = {k: _interval(values, origin[k], draws, level) for k, values in samples.items()}
    return Bootstrap(measured, intervals, tuple(failed), level, seed, experiment.settings["seed"])


def bootstrap(
    image: Images,
    model: Model = "sersic",
    *,
    draws: int = 199,
    seed: int = 0,
    fit_seed: int = 0,
    level: float = 0.95,
    noise: Noise | None = None,
    accept: Callable[[PhotometricFit], bool] | None = None,
    workers: int = 1,
    **settings: Any,
) -> Bootstrap:
    """Repeat a complete fit at the fitted detector mean for percentile intervals.

    Parameters
    ----------
    image : ImageData or mapping
        Original observation, with PSF and sky already present.
    model : str or mapping, optional
        Original fitting recipe including its starting values.
    draws : int, optional
        Independent noisy replicates of the fitted detector mean.
    seed, fit_seed : int, optional
        Root simulation seed and fixed optimizer seed respectively.
    level : float, optional
        Central interval probability, strictly between zero and one.
    noise : callable, optional
        Draw a new observation from (expectation, rng), as for recover.
    accept : callable, optional
        Additional acceptance rule on each converged fit.
    workers : int, optional
        Threads for independent draws. Limit external BLAS threads separately.
    **settings : keyword arguments
        Options for fit, including known noise, starts and constraints.

    Returns
    -------
    Bootstrap
        Original fit, intervals keyed as in its summary and zero-based failures.

    Notes
    -----
    The plug-in distribution is conditional on the chosen model, detector
    and noise recipe. Check actual coverage under independent injections.
    Parameters at a boundary or with competing modes need particular care.
    The interval uses successful finite draws. The envelope additionally
    allows all missing values to occupy either tail. Neither is a posterior.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import bootstrap
    >>> result = bootstrap(
    ...     ImageData(np.array([[10.0, 0.0]])), "point", draws=8, fixed={"point.x0": 0.5, "point.y0": 0.5}, variance=1
    ... )
    >>> assert result.intervals["point.flux"].n == 8
    """
    draws = as_integer(draws, "draws")
    seed = as_integer(seed, "seed", 0)
    workers = as_integer(workers, "workers")
    level = probability(level, "level")
    experiment = Experiment(image, {"model": model}, None, settings, fit_seed, noise)
    measured = experiment.fits(image)["model"]
    if not accepted(measured, accept):
        raise ValueError("A plug-in bootstrap needs a converged, accepted measurement.")
    return _refit(experiment, "model", measured, draws=draws, seed=seed, level=level, accept=accept, workers=workers)
