"""
Per-bin statistic plug-in system for BinNDResult.

Design
------
Statistics are registered as :class:`BinStatisticBase` subclasses.  Each class
auto-registers itself via ``__init_subclass__``.  :meth:`BinStatisticBase.valid`
is the matching gate: given a raw key token it returns an instance of the
statistic if the token is recognised, or ``None`` otherwise.

Pipeline query syntax
---------------------
String queries in :class:`~.result.BinNDResult` use ``"."`` as separator:

    ``"mass.sum"``       → field=``"mass"``, pipeline=[``Sum``]
    ``"vz.abs.mean"``    → field=``"vz"``,   pipeline=[``Abs``, ``Mean``]
    ``"vz.p16"``         → field=``"vz"``,   pipeline=[``Percentile(16)``]

Parsing rules
-------------
Given a dot-separated query string, the parser splits at the *last* position
such that the suffix is a recognised statistic token.  The prefix is the field
name; the remaining intermediate tokens (if any) are treated as a *transform
pipeline* applied to the raw particle array before the final reduction.

Supported pipeline transforms are stored in ``_PIPELINE_TRANSFORMS`` and can be
extended with :func:`register_pipeline_transform`.  Built-in transforms:
``abs``, ``log``, ``log10``, ``sqrt``, ``square``.

Empty bin → each statistic returns ``np.nan`` (or 0 for ``count``).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from pynbody.units import NoUnit, Unit

# The quantile engine lives in its own module; re-exported here because
# ``bins.statistics`` is the import path the calculators and tests use.
from ._weighted_quantiles import (
    _as_float,
    bucketed_weighted_percentiles,
    weighted_percentiles,
)

if TYPE_CHECKING:
    from .arrays import BinsArray
    from .result import BinNDResult


StatisticFunc = Callable[[Any, Any | None], float]

__all__ = [
    "BinStatisticBase",
    "BinNDStatAccessor",
    "parse_pipeline_key",
    "apply_pipeline",
    "get_statistic",
    "evaluate_statistic",
    "is_statistic_name",
    "bucketed_weighted_percentiles",
    "weighted_percentiles",
    "register_pipeline_transform",
    # built-in statistics
    "Mean",
    "Sum",
    "Percentile",
    "Median",
    "RMS",
    "Dispersion",
]

_REGISTRY: list[type[BinStatisticBase]] = []

# ---------------------------------------------------------------------------
# Pipeline transform registry
# ---------------------------------------------------------------------------

_PIPELINE_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "abs": np.abs,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "square": np.square,
}


class StatRegistry:
    """Registry of registered :class:`BinStatisticBase` subclasses."""

    def __init__(self, classes: list[type[BinStatisticBase]] | None = None) -> None:
        self._classes = classes if classes is not None else []

    def register(self, cls: type[BinStatisticBase]) -> None:
        self._classes.append(cls)

    def get(self, key: str) -> BinStatisticBase | None:
        for cls in reversed(self._classes):
            inst = cls.valid(key)
            if inst is not None:
                return inst
        return None

    def keys(self) -> list[str]:
        return [cls.example_name for cls in self._classes if cls.example_name is not None]


class PipelineParser:
    """Registry of element-wise transforms and dot-notation query parsing."""

    def __init__(self, transforms: dict[str, Callable[[np.ndarray], np.ndarray]]) -> None:
        self._transforms = transforms

    def known(self, token: str) -> bool:
        return token in self._transforms

    def register(self, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False) -> None:
        if not overwrite and name in self._transforms:
            raise KeyError(f"Pipeline transform {name!r} is already registered.")
        self._transforms[name] = func

    def apply(self, arr: np.ndarray, transforms: list[str]) -> np.ndarray:
        out = arr
        for t in transforms:
            fn = self._transforms.get(t)
            if fn is None:
                raise KeyError(f"Unknown pipeline transform {t!r}. Known transforms: {sorted(self._transforms)}.")
            if not isinstance(out, SimArray) or fn is np.square or fn is np.sqrt:
                out = fn(out)
            else:
                # Keep the ndarray interface for registered transforms. Pynbody
                # 2.8 returns unknown units for abs and both logarithms.
                units = Unit("1") if fn is np.log or fn is np.log10 else out.units
                transformed = fn(np.asarray(out))
                out = (
                    transformed
                    if isinstance(transformed, SimArray)
                    else SimArray(np.asarray(transformed), units, copy=False)
                )
        return out

    def parse(self, key: str) -> tuple[str, list[str], BinStatisticBase, str | None] | None:
        weight_field: str | None = None
        core_key = key
        if "@" in key:
            core_key, weight_field = key.rsplit("@", 1)
            if not weight_field:
                return None

        if "." not in core_key:
            return None
        parts = core_key.split(".")
        if len(parts) < 2:
            return None

        terminal_token = parts[-1]
        stat = get_statistic(terminal_token)
        if stat is None:
            return None

        field = parts[0]
        transforms = parts[1:-1]
        for t in transforms:
            if not self.known(t):
                return None

        return field, transforms, stat, weight_field

    def transform_keys(self) -> list[str]:
        return sorted(self._transforms.keys())


STAT_REGISTRY = StatRegistry(_REGISTRY)
PIPELINE_PARSER = PipelineParser(_PIPELINE_TRANSFORMS)


def register_pipeline_transform(
    name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
) -> None:
    """Register a named element-wise transform for use in pipeline queries.

    After registration, queries like ``"field.{name}.mean"`` apply *func*
    element-wise to the particle array before the terminal statistic.

    Parameters
    ----------
    name:
        Token string used in dot-notation queries (e.g. ``"log10"``).
    func:
        A callable ``(np.ndarray) -> np.ndarray`` applied element-wise.
    overwrite:
        If ``False`` (default), raise :exc:`KeyError` if *name* is already registered.

    Examples
    --------
    >>> import numpy as np
    >>> register_pipeline_transform("double", lambda a: a * 2)
    >>> bins["mass.double.sum"]  # per-bin sum of doubled mass
    """
    PIPELINE_PARSER.register(name, func, overwrite=overwrite)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class BinStatisticBase:
    """Abstract base for per-bin statistics.

    Subclass and implement ``__call__``.  Override ``valid`` to control which
    string key(s) this statistic matches.  Set ``example_name`` to a
    representative key string (used for autocomplete).

    Subclasses auto-register in ``_REGISTRY`` via ``__init_subclass__``.
    Pass ``abstract=True`` to declare an intermediate base class that should
    *not* be registered::

        class MyWeightedBase(BinStatisticBase, abstract=True): ...
    """

    example_name: str | None = None

    def __init_subclass__(cls, abstract: bool = False, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if abstract:
            return
        if getattr(cls, "example_name", None) is None:
            warnings.warn(
                f"BinStatisticBase subclass {cls.__name__!r} is missing example_name; "
                "add one for completions to work correctly.",
                stacklevel=2,
            )
        STAT_REGISTRY.register(cls)

    def __init__(self, key: str) -> None:
        self.key = key

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        raise NotImplementedError

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray | None:
        """Compute statistic over all bins simultaneously without a Python loop.

        Parameters
        ----------
        values:
            Float array for valid (assigned) particles only, with any pipeline
            transforms already applied.  Shape ``(n_valid,)``.
        bins:
            Flat bin index for each valid particle.  All values are ``>= 0``.
            Shape ``(n_valid,)``.
        weights:
            Weight array for valid particles, or ``None``.  Shape ``(n_valid,)``.
        nbins:
            Total number of bins.

        Returns
        -------
        np.ndarray or None
            1-D float array of length ``nbins`` (``np.nan`` for empty bins),
            or ``None`` to fall back to the per-bin Python loop.
        """
        return None

    @classmethod
    def valid(cls, key: str) -> BinStatisticBase | None:
        """Return an instance if *key* matches this statistic, else ``None``."""
        if cls.example_name is not None and key == cls.example_name:
            return cls(key)
        return None


# ---------------------------------------------------------------------------
# Registry lookup
# ---------------------------------------------------------------------------


def get_statistic(key: str) -> BinStatisticBase | None:
    """Return the first registered statistic matching *key*, or ``None``."""
    return STAT_REGISTRY.get(key)


# ---------------------------------------------------------------------------
# Pipeline key parsing
# ---------------------------------------------------------------------------


def _known_transform_token(token: str) -> bool:
    return PIPELINE_PARSER.known(token)


def parse_pipeline_key(key: str) -> tuple[str, list[str], BinStatisticBase, str | None] | None:
    """Parse a dot-notation query into ``(field, transforms, terminal_stat, weight_field)``.

    ``"vz.abs.mean"``     → ``("vz", ["abs"], Mean, None)``
    ``"mass.sum"``        → ``("mass", [], Sum, None)``
    ``"age.mean@mass"``   → ``("age", [], Mean, "mass")``   # mass-weighted mean

    The optional ``@weight_field`` suffix specifies the SimSnap field to use as
    per-particle weights.  Any string that is a valid SimSnap array key is
    accepted.

    Returns ``None`` if the key has no ``"."`` or the suffix is not a
    recognised statistic.
    """
    return PIPELINE_PARSER.parse(key)


def parse_stat_key(key: str) -> tuple[str, str] | None:
    """Return the legacy unweighted ``(field, statistic)`` pair, if the query has one."""
    warnings.warn("parse_stat_key is deprecated; use parse_pipeline_key instead", DeprecationWarning, stacklevel=2)
    parsed = parse_pipeline_key(key)
    if parsed is None:
        return None
    field, transforms, statistic, weight = parsed
    return None if transforms or weight is not None else (field, statistic.key)


def apply_pipeline(arr: np.ndarray, transforms: list[str]) -> np.ndarray:
    """Apply named element-wise transforms to *arr*."""
    return PIPELINE_PARSER.apply(arr, transforms)


def prepare_statistic(
    values: Any, transforms: list[str], statistic: BinStatisticBase, weights: Any
) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """Transform in pynbody units, then give the numerical reducers plain floats.

    Logarithms measure the ratio to one current input unit. Only an
    unnormalized sum keeps the weight unit in the result.
    """
    units = getattr(values, "units", None)
    data = np.asarray(values, dtype=float)
    if transforms:
        transformed = apply_pipeline(SimArray(data, units, copy=False), transforms)
        assert isinstance(transformed, SimArray)
        units = transformed.units
        data = np.asarray(transformed)
    weight_units = getattr(weights, "units", None)
    if isinstance(statistic, Sum) and weight_units is not None and not isinstance(weight_units, NoUnit):
        units = weight_units if units is None or isinstance(units, NoUnit) else units * weight_units
    return data, None if weights is None else np.asarray(weights, dtype=float), units


def _weighted_mean(arr: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(np.mean(arr))
    w = _as_float(weights)
    denom = float(np.sum(w))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(arr * w) / denom)


def _bincount_nan(bins: np.ndarray, values: np.ndarray, nbins: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (counts, weighted_sums) of length *nbins*; counts dtype is intp."""
    counts = np.bincount(bins, minlength=nbins).astype(np.intp)
    sums = np.bincount(bins, weights=values, minlength=nbins)
    return counts, sums
# ---------------------------------------------------------------------------
# Built-in statistics
# ---------------------------------------------------------------------------


class Mean(BinStatisticBase):
    """Weighted arithmetic mean."""

    example_name = "mean"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        return _weighted_mean(_as_float(arr), weight)

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        if weights is None:
            counts, sums = _bincount_nan(bins, v, nbins)
            with np.errstate(invalid="ignore"):
                return np.where(counts > 0, sums / counts, np.nan)
        w = weights.astype(float, copy=False)
        counts = np.bincount(bins, minlength=nbins).astype(np.intp)
        w_sums = np.bincount(bins, weights=w, minlength=nbins)
        vw_sums = np.bincount(bins, weights=v * w, minlength=nbins)
        with np.errstate(invalid="ignore"):
            return np.where((counts > 0) & (w_sums != 0.0), vw_sums / w_sums, np.nan)

    @classmethod
    def valid(cls, key: str) -> Mean | None:
        return cls(key) if key.lower() == "mean" else None


class Sum(BinStatisticBase):
    """Sum of values, multiplied by the supplied weights when present."""

    example_name = "sum"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        values = _as_float(arr)
        return float(np.sum(values if weight is None else values * _as_float(weight)))

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        if weights is not None:
            v = v * weights
        counts, sums = _bincount_nan(bins, v, nbins)
        return np.where(counts > 0, sums, np.nan)

    @classmethod
    def valid(cls, key: str) -> Sum | None:
        return cls(key) if key.lower() == "sum" else None


class Percentile(BinStatisticBase):
    """Weighted/unweighted percentile.  Matches keys like ``p16``, ``p84``."""

    example_name = "p16"

    def __init__(self, key: str, percentile: float) -> None:
        super().__init__(key)
        self.percentile = percentile

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        a = _as_float(arr)
        if weight is None:
            return float(np.percentile(a, self.percentile))
        return float(weighted_percentiles(a, _as_float(weight), self.percentile))

    @classmethod
    def valid(cls, key: str) -> Percentile | None:
        m = re.fullmatch(r"p(\d{1,3}(?:\.\d+)?)", key.lower())
        if m:
            pct = float(m.group(1))
            if 0.0 <= pct <= 100.0:
                return cls(key, pct)
        return None


class Median(BinStatisticBase):
    """Median (equivalent to p50)."""

    example_name = "median"
    percentile = 50.0

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        return Percentile("p50", self.percentile)(arr, weight)

    @classmethod
    def valid(cls, key: str) -> Median | None:
        return cls(key) if key.lower() in {"median", "med"} else None


class RMS(BinStatisticBase):
    """Root-mean-square."""

    example_name = "rms"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        a = _as_float(arr)
        if weight is None:
            return float(np.sqrt(np.mean(a * a)))
        w = _as_float(weight)
        denom = float(np.sum(w))
        if denom == 0.0:
            return float("nan")
        return float(np.sqrt(np.sum(a * a * w) / denom))

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        v = values.astype(float, copy=False)
        if weights is None:
            counts, sq_sums = _bincount_nan(bins, v * v, nbins)
            with np.errstate(invalid="ignore"):
                return np.where(counts > 0, np.sqrt(sq_sums / counts), np.nan)
        w = weights.astype(float, copy=False)
        counts = np.bincount(bins, minlength=nbins).astype(np.intp)
        w_sums = np.bincount(bins, weights=w, minlength=nbins)
        sq_w_sums = np.bincount(bins, weights=v * v * w, minlength=nbins)
        with np.errstate(invalid="ignore"):
            return np.where((counts > 0) & (w_sums != 0.0), np.sqrt(sq_w_sums / w_sums), np.nan)

    @classmethod
    def valid(cls, key: str) -> RMS | None:
        return cls(key) if key.lower() == "rms" else None


class Dispersion(BinStatisticBase):
    """Population dispersion from the weighted mean of squared deviations.

    Work relative to a sample in each bin so a large offset cannot round
    away the mean of a small spread. A particle with negligible weight
    should not set the velocity origin for the rest of the bin.
    """

    example_name = "disp"

    def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
        if len(arr) == 0:
            return float("nan")
        values = _as_float(arr)
        origin = values.flat[0 if weight is None else np.argmax(np.abs(weight))]
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = values - origin
            residual -= _weighted_mean(residual, weight)
            return float(np.sqrt(_weighted_mean(residual * residual, weight)))

    @staticmethod
    def _origins(values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int) -> np.ndarray:
        """Choose the smallest sample among those with the largest weight magnitude."""
        if weights is not None:
            magnitude = np.abs(weights)
            peak = np.zeros(nbins)
            np.maximum.at(peak, bins, magnitude)
            values = np.where(magnitude == peak[bins], values, np.inf)
        origin = np.full(nbins, np.inf)
        np.minimum.at(origin, bins, values)
        return origin

    def vectorized_call(
        self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
    ) -> np.ndarray:
        mean = Mean("mean")
        with np.errstate(invalid="ignore", divide="ignore"):
            residual = values - self._origins(values, bins, weights, nbins)[bins]
            residual -= mean.vectorized_call(residual, bins, weights, nbins)[bins]
            return np.sqrt(mean.vectorized_call(residual * residual, bins, weights, nbins))

    @classmethod
    def valid(cls, key: str) -> Dispersion | None:
        return cls(key) if key.lower() in {"disp", "dispersion"} else None


# ---------------------------------------------------------------------------
# BinNDStatAccessor
# ---------------------------------------------------------------------------


class BinNDStatAccessor:
    """Accessor returned by ``bins.stat`` that dispatches string pipeline keys.

    For extended documentation and examples of supported query syntax, see
    :class:`BinStatisticBase` and :func:`parse_pipeline_key`.
    """

    def __init__(self, owner: BinNDResult) -> None:
        self._owner = owner

    def __repr__(self) -> str:
        return f"<BinNDStatAccessor for {self._owner}>"

    def __getitem__(self, key: str) -> BinsArray:
        return self._owner._resolve_query(key)

    def __call__(
        self,
        field: str,
        statistic: str,
        *,
        weight: str | Callable[[Any], Any] | Any | None = None,
        transforms: list[str] | None = None,
    ) -> BinsArray:
        """Evaluate an explicit per-bin statistic and return a cached :class:`BinsArray`.

        Equivalent to ``bins["field.stat"]`` but accepts optional transforms and
        weight::

            bins.stat("mass", "mean", weight="mass")
            bins.stat("vz", "mean", transforms=["abs"])
        """
        return self._owner._stat_explicit(field, statistic, weight=weight, transforms=transforms)

    def keys(self) -> list[str]:
        return STAT_REGISTRY.keys()

    def transform_keys(self) -> list[str]:
        return PIPELINE_PARSER.transform_keys()

    def _ipython_key_completions_(self) -> list[str]:
        return self.keys()


# ---------------------------------------------------------------------------
# Compatibility shims for old code that imported from this module
# ---------------------------------------------------------------------------


def evaluate_statistic(values: Any, statistic: str, weights: Any | None = None) -> float:
    """Compatibility shim.  Prefer :func:`get_statistic`."""
    stat = get_statistic(statistic)
    if stat is None:
        raise KeyError(f"Unknown statistic {statistic!r}.")
    arr = np.asarray(values, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float)
    return stat(arr, w)


def is_statistic_name(name: str) -> bool:
    """Return True if *name* is a recognised statistic key."""
    return get_statistic(name) is not None
