"""Held-out, finite-sample calibration for searches over projected components."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

import numpy as np
from scipy.special import ndtri

from pynbodyext.util._integers import as_integer

from ._bootstrap import displacement, estimates
from ._data import detectors
from ._model import number
from ._statistics import Rate, Threshold, probability, rate
from .experiments import Experiment, accepted, prediction, repeated
from .result import compare

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._model import Model
    from .experiments import Images, Noise
    from .result import PhotometricFit

    Statistic = str | Callable[[PhotometricFit, PhotometricFit], float]


@dataclass(frozen=True)
class Injection:
    """Supply detector pixels and known projected parameters in fit units.

    Parameters
    ----------
    image : ImageData or mapping
        Expected detector image, including sky and PSF. Within a sequence of
        external controls this is an already realized observation.
    truth : mapping
        Names from the fit summary, including band suffixes on amplitudes
        and ratios. Position angles use degrees. Omit quantities without a
        well-defined counterpart in the fitted projection.

    Notes
    -----
    Each matching candidate contributes to the recovery estimate, including
    candidates that do not win the comparison.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import Injection
    >>> source = Injection(ImageData(np.array([[8.0, 1.0]])), {"star.flux": 7.0})
    >>> assert source.truth["star.flux"] == 7.0
    """

    image: Images
    truth: Mapping[str, float]


if TYPE_CHECKING:
    Source = Images | Injection | Callable[[np.random.Generator], Images | Injection] | Sequence[Images | Injection]


@dataclass(frozen=True)
class Draw:
    """Retain the winning alternative, failure information and one decision.

    Notes
    -----
    Training records have no status. A failed fit or unavailable statistic
    prevents selection. The winner records the highest improvement even
    when the fitted statistic does not exceed the threshold. The reference
    records the best member of the group without the tested component.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import calibrate
    >>> image = ImageData(np.array([[4.0, 1.0, 1.0]]))
    >>> result = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     variance=1,
    ...     alpha=0.2,
    ...     train=4,
    ...     draws=3,
    ... )
    >>> assert result.training[0].status is None
    >>> assert result.observed.status == result.decision
    """

    statistic: float | None
    winner: str | None
    failed: tuple[str, ...]
    failed_starts: dict[str, int]
    flags: dict[str, tuple[str, ...]]
    status: str | None = None
    reference: str | None = None


@dataclass(frozen=True)
class Recovery:
    """Summarize errors on estimable fits and coverage of local intervals.

    Notes
    -----
    Bias is the mean fitted minus true projected value. Undefined local
    errors count as unknown for coverage. The denominators count draws
    with a supplied truth for that parameter.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import Injection, calibrate
    >>> image = ImageData(np.array([[4.0, 1.0, 1.0]]))
    >>> result = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     alternative=Injection(image, {"point.flux": 4.0}),
    ...     variance=1,
    ...     alpha=0.2,
    ...     train=4,
    ...     draws=3,
    ... )
    >>> assert result.alternative.parameters["null"]["point.flux"].total == 3
    """

    n: int
    total: int
    bias: float | None
    rmse: float | None
    coverage: Rate


@dataclass(frozen=True)
class Evaluation:
    """Retain all independent test outcomes and per-model parameter recovery.

    Notes
    -----
    The detection count includes all held-out draws. Parameters are
    indexed first by candidate and then by fit summary field.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import calibrate
    >>> image = ImageData(np.array([[4.0, 1.0, 1.0]]))
    >>> result = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     variance=1,
    ...     alpha=0.2,
    ...     train=4,
    ...     draws=3,
    ... )
    >>> assert len(result.null.draws) == result.null.detections.total == 3
    """

    draws: tuple[Draw, ...]
    parameters: dict[str, dict[str, Recovery]]
    detections: Rate


@dataclass(frozen=True)
class Calibration:
    """Report a measured search, training statistics and held-out experiments.

    Notes
    -----
    The larger endpoint of threshold_bounds is the conservative cutoff,
    or threshold is None if it is unbounded. The threshold confidence
    interval describes the population quantile under independent controls.
    The p_bounds bracket the upper-tail Monte Carlo rank for the observed
    statistic, including all assignments of missing training statistics.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import calibrate
    >>> image = ImageData(np.array([[4.0, 1.0, 1.0]]))
    >>> result = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     variance=1,
    ...     alpha=0.2,
    ...     train=4,
    ...     draws=3,
    ... )
    >>> assert result.null_source == "plug_in" and len(result.training) == 4
    """

    fits: dict[str, PhotometricFit]
    observed: Draw
    training: tuple[Draw, ...]
    null: Evaluation
    alternative: Evaluation | None
    null_source: str
    validation_source: str
    threshold: float | None
    threshold_bounds: tuple[float, float]
    threshold_ci: tuple[float, float]
    p_bounds: tuple[float, float] | None
    alpha: float
    confidence: float
    level: float
    seed: int
    fit_seed: int
    reference: str | tuple[str, ...]
    statistic: str
    alternative_source: str | None

    @property
    def training_failures(self) -> int:
        """Count training comparisons with no valid statistic."""
        return sum(draw.statistic is None for draw in self.training)

    @property
    def decision(self) -> str:
        """Three-way decision on the measured image."""
        assert self.observed.status is not None
        return self.observed.status

    @property
    def fpr(self) -> Rate:
        """Detection rate on independent controls."""
        return self.null.detections

    @property
    def completeness(self) -> Rate | None:
        """Detection rate on independent injections, if supplied."""
        return self.alternative.detections if self.alternative is not None else None

    @property
    def false_negative_rate(self) -> Rate | None:
        """Non-detection rate on injections, retaining unresolved comparisons."""
        c = self.completeness
        return None if c is None else rate(c.not_detected, c.detected, c.total, self.confidence)

    def to_dict(self) -> dict[str, Any]:
        """Return portable summaries and retain measured fits as typed values."""
        misses = self.false_negative_rate
        return {
            **asdict(replace(self, fits={})),
            "decision": self.decision,
            "fits": self.fits.copy(),
            "training_failures": self.training_failures,
            "fpr": asdict(self.fpr),
            "completeness": None if self.completeness is None else asdict(self.completeness),
            "false_negative_rate": None if misses is None else asdict(misses),
        }


def _gain(reference: PhotometricFit, candidate: PhotometricFit, statistic: Statistic) -> float | None:
    if callable(statistic):
        # Unlike two independently stored custom fits, all candidates in
        # one Experiment share the very same objective object.
        if reference.fingerprint != candidate.fingerprint:
            raise ValueError("Custom statistics require the same measurement and objective.")
        gain = float(statistic(reference, candidate))
    else:
        differences = compare(reference, candidate)
        delta = differences["delta_" + statistic]
        if delta is None:
            return None
        gain = -float(delta)
        # A zero-amplitude component can change the reduction order of the
        # same residual. Preserve penalties but tie such numerical scores.
        raw = differences["delta_score"]
        if abs(raw) <= 32 * np.finfo(float).eps * max(reference.score, candidate.score):
            gain += raw
    return gain if np.isfinite(gain) else None


@dataclass(frozen=True)
class _Search:
    experiment: Experiment
    references: tuple[str, ...]
    statistic: Statistic
    accept: Callable[[PhotometricFit], bool] | None

    def _best(
        self, fits: dict[str, PhotometricFit], anchor: str, labels: Sequence[str]
    ) -> tuple[float | None, str | None]:
        """Rank one side against a common anchor, breaking ties by label."""
        best = winner = None
        for label in labels:
            gain = 0.0 if label == anchor else _gain(fits[anchor], fits[label], self.statistic)
            if gain is None:
                return None, None
            if best is None or gain > best:
                best, winner = gain, label
        return best, winner

    def measure(self, image: Images) -> tuple[Draw, dict[str, PhotometricFit]]:
        fits = self.experiment.fits(image)
        failed = tuple(k for k, f in fits.items() if not accepted(f, self.accept))
        starts = {k: sum(not t["success"] for t in f.trials) for k, f in fits.items()}
        flags = {k: f.flags for k, f in fits.items()}
        reference = gain = winner = None
        # An unsuccessful alternative still permits a fitted null mean.
        # An incomplete reference search does not.
        if not set(failed).intersection(self.references):
            _, reference = self._best(fits, self.references[0], self.references)
        if not failed and reference is not None:
            gain, winner = self._best(fits, reference, sorted(fits.keys() - self.references))
        return Draw(gain, winner, failed, starts, flags, reference=reference), fits


def _errors(
    fits: dict[str, PhotometricFit], failed: tuple[str, ...], truth: Mapping[str, float], critical: float
) -> dict[tuple[str, str], tuple[float | None, bool | None]]:
    output: dict[tuple[str, str], tuple[float | None, bool | None]] = {}
    if not truth:
        return output
    for name, result in fits.items():
        values = estimates(result)
        row = result.summary()
        for key in truth.keys() & values.keys():
            target = number(truth[key], key)
            error = covered = None
            if name not in failed and key not in result.unidentified and np.isfinite(values[key]):
                error = displacement(result, key, values[key], target)
                sigma = row["error." + key]
                if np.isfinite(sigma) and sigma > 0:
                    covered = bool(abs(error) <= critical * sigma)
            output[name, key] = (error, covered)
    missing = truth.keys() - {key for _, key in output}
    if missing:
        raise ValueError(f"No candidate estimates the supplied truth: {sorted(missing)}.")
    return output


def _recovery(values: list[tuple[float | None, bool | None]], confidence: float) -> Recovery:
    errors = [v for v, _ in values if v is not None]
    yes = sum(c is True for _, c in values)
    no = sum(c is False for _, c in values)
    return Recovery(
        len(errors),
        len(values),
        float(np.mean(errors)) if errors else None,
        float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        rate(yes, no, len(values), confidence),
    )


def _source(source: Source) -> str:
    if callable(source):
        return "recipe"
    if isinstance(source, Sequence):
        return "controls"
    return "expectation"


@dataclass(frozen=True)
class _Trials:
    search: _Search
    seed: int
    workers: int
    confidence: float
    level: float
    _training: WeakValueDictionary[int, np.ndarray] = field(default_factory=WeakValueDictionary, init=False)

    def _check_control(self, images: Images, *, training: bool) -> None:
        """Reject shared realizations without rereading or pinning a lazy sequence."""
        for band in detectors(images).values():
            pixels = band.data
            if training:
                overlap = any(pixels is observed.data for observed in self.search.experiment.images.values())
                self._training[id(pixels)] = pixels
            else:
                overlap = id(pixels) in self._training
            if overlap:
                raise ValueError("Use distinct realized images for threshold training and evaluation.")

    def evaluate(
        self, source: Source, stream: int, count: int, threshold: Threshold | None, offset: int = 0
    ) -> Evaluation:
        experiment = self.search.experiment
        critical = float(ndtri((1 + self.level) / 2))
        if isinstance(source, Sequence) and len(source) < offset + count:
            raise ValueError("Supply distinct realized controls for the entire training and held-out samples.")

        def run(i: int) -> tuple[Draw, dict[tuple[str, str], tuple[float | None, bool | None]], Images | None]:
            recipe, noise = np.random.SeedSequence(self.seed, spawn_key=(stream, i)).spawn(2)
            item = (
                source[offset + i]
                if isinstance(source, Sequence)
                else (source(np.random.default_rng(recipe)) if callable(source) else source)
            )
            image = item.image if isinstance(item, Injection) else item
            truth = item.truth if isinstance(item, Injection) else {}
            control = image if isinstance(source, Sequence) else None
            if control is None:
                image = experiment.sample(image, np.random.default_rng(noise), self.seed, offset + i)
            draw, fits = self.search.measure(image)
            if threshold is None:
                return draw, {}, control
            draw = replace(draw, status=threshold.decide(draw.statistic))
            return draw, _errors(fits, draw.failed, truth, critical), control

        draws = []
        measurements: dict[tuple[str, str], list[tuple[float | None, bool | None]]] = {}
        for draw, errors, control in repeated(run, count, self.workers):
            if control is not None:
                self._check_control(control, training=threshold is None)
            draws.append(draw)
            for key, value in errors.items():
                measurements.setdefault(key, []).append(value)
        parameters: dict[str, dict[str, Recovery]] = {}
        for (model, parameter), pairs in sorted(measurements.items()):
            parameters.setdefault(model, {})[parameter] = _recovery(pairs, self.confidence)
        yes = sum(d.status == "detected" for d in draws)
        no = sum(d.status == "not_detected" for d in draws)
        return Evaluation(tuple(draws), parameters, rate(yes, no, count, self.confidence))


def calibrate(
    image: Images,
    models: Mapping[str, Model],
    *,
    reference: str | Sequence[str] = "null",
    null: Source | None = None,
    validation_null: Source | None = None,
    alternative: Source | None = None,
    train: int = 199,
    draws: int = 100,
    alpha: float = 0.05,
    confidence: float = 0.95,
    level: float = 0.95,
    seed: int = 0,
    fit_seed: int = 0,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    statistic: Statistic = "score",
    accept: Callable[[PhotometricFit], bool] | None = None,
    noise: Noise | None = None,
    workers: int = 1,
    **settings: Any,
) -> Calibration:
    """Calibrate the best improvement over a reference using independent controls.

    Parameters
    ----------
    image : ImageData or mapping
        Observed pixels on which to rerun the complete search.
    models : mapping
        Named candidate recipes, including the reference. Use the original
        starting values, constraints, geometry searches and solver budgets.
    reference : str or sequence of str, optional
        Model or group of models without the tested component. Re-select
        the best reference and best alternative on every realization.
    null, alternative : image, Injection, callable or sequence, optional
        Noiseless detector means including PSF and sky, optionally with
        projected truth in Injection. A callable receives an independent
        generator per draw. A sequence supplies already noisy observations
        in order, training controls first. By default null uses the fitted
        reference mean. Omit alternative to skip completeness estimation.
    validation_null : image, Injection, callable or sequence, optional
        Separate null population for testing transfer across conditions.
        Default to independent realizations of null. With a separate sequence
        or recipe, supply all training draws in null and all test draws here.
    train, draws : int, optional
        Number of threshold-training controls and separate test draws per arm.
    alpha : float, optional
        Target upper-tail probability. Ties do not count as detections.
    confidence : float, optional
        Confidence for binomial rates and the null population quantile.
    level : float, optional
        Nominal central probability for checking local Gaussian error coverage.
    seed, fit_seed : int, optional
        Simulation seed and optimizer seed, fixed separately.
    options : mapping, optional
        Candidate-specific settings as for recover.
    statistic : str or callable, optional
        Improvement in score, aic, aicc or bic. The built-ins treat scores
        within 32 double-precision epsilons of the larger score as equal
        before applying the penalty. A callable takes two matching
        fits (reference, candidate) and returns a larger-is-better scalar.
        A custom residual shared by the entire search requires a callable statistic.
        With multiple references the gain must induce the same ordering
        for any baseline. Rank references against the first label in
        lexical order and alternatives against the winning reference.
    accept : callable, optional
        Additional quality rule on every converged fit. A single failed or
        rejected candidate makes that search inconclusive.
    noise : callable, optional
        Replace the default noise realization as for recover.
    workers : int, optional
        Independent draw threads. Use thread-safe callbacks and limit BLAS
        threads before importing numerical libraries.
    **settings : keyword arguments
        Common fit settings including starts, response and known noise.

    Returns
    -------
    Calibration
        Measured fits, rank and threshold bounds, all training statistics,
        independent three-way test outcomes, rates and parameter checks.

    Notes
    -----
    A fitted null is a conditional plug-in approximation. The Monte Carlo
    rank argument requires exchangeable controls and a predeclared search.
    Selection among many tested images needs a separate multiplicity rule.
    A projected component does not identify dynamical membership.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.imaging.image import ImageData
    >>> from pynbodyext.imaging.photometry import calibrate
    >>> image = ImageData(np.array([[5.0, 2.0, 2.0]]))
    >>> report = calibrate(
    ...     image,
    ...     {"null": "point", "sky": "point"},
    ...     options={"sky": {"sky": True}},
    ...     train=19,
    ...     draws=4,
    ...     fixed={"point.x0": 0.5, "point.y0": 0.5},
    ...     variance=1,
    ... )
    >>> assert report.fpr.total == 4
    """
    train = as_integer(train, "train")
    draws = as_integer(draws, "draws")
    workers = as_integer(workers, "workers")
    seed = as_integer(seed, "seed", 0)
    fit_seed = as_integer(fit_seed, "fit_seed", 0)
    alpha = probability(alpha, "alpha")
    confidence = probability(confidence, "confidence")
    level = probability(level, "level")
    if not callable(statistic) and statistic not in ("score", "aic", "aicc", "bic"):
        raise ValueError("Choose score, aic, aicc, bic or a callable statistic.")
    if callable(settings.get("objective")) and not callable(statistic):
        raise ValueError("A custom objective requires an explicit callable statistic.")
    experiment = Experiment(image, models, options, settings, fit_seed, noise)
    if not isinstance(reference, Sequence):
        raise ValueError("Supply a reference label or a sequence of labels.")
    labels = (reference,) if isinstance(reference, str) else tuple(reference)
    if (
        not labels
        or any(not isinstance(label, str) or label not in models for label in labels)
        or len(set(labels)) != len(labels)
        or len(labels) == len(models)
    ):
        raise ValueError("Include distinct named references and at least one alternative.")
    references = tuple(sorted(labels))
    if isinstance(null, Sequence) and null is validation_null:
        raise ValueError("Use distinct control sequences or omit validation_null to split the sample.")
    search = _Search(experiment, references, statistic, accept)
    observed, fits = search.measure(image)
    trials = _Trials(search, seed, workers, confidence, level)
    source = "plug_in" if null is None else _source(null)
    if null is None and observed.reference is not None:
        null = prediction(fits[observed.reference])
    if null is None:
        source = "unavailable"
        training: tuple[Draw, ...] = ()
    else:
        training = trials.evaluate(null, 0, train, None).draws
    threshold = Threshold((r.statistic for r in training), alpha, confidence)
    if validation_null is not None:
        controls = trials.evaluate(validation_null, 1, draws, threshold)
    elif null is not None:
        controls = trials.evaluate(null, 1, draws, threshold, train)
    else:
        controls = Evaluation((), {}, rate(0, 0, 0, confidence))
    injections = None if alternative is None else trials.evaluate(alternative, 2, draws, threshold)
    return Calibration(
        fits=fits,
        observed=replace(observed, status=threshold.decide(observed.statistic)),
        training=training,
        null=controls,
        alternative=injections,
        null_source=source,
        validation_source=source if validation_null is None else _source(validation_null),
        threshold=threshold.value,
        threshold_bounds=threshold.bounds,
        threshold_ci=threshold.ci,
        p_bounds=threshold.tail(observed.statistic),
        alpha=alpha,
        confidence=confidence,
        level=level,
        seed=seed,
        fit_seed=fit_seed,
        reference=reference if isinstance(reference, str) else references,
        statistic="custom" if callable(statistic) else statistic,
        alternative_source=None if alternative is None else _source(alternative),
    )
