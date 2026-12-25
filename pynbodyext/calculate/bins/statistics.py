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

import inspect
import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Generic, TypeVar, cast

import numpy as np
from pynbody.array import SimArray
from pynbody.units import Unit

from ._stat_core import (
    DOTTED_REGISTRIES,
    STAT_REGISTRY as STAT_REGISTRY,
    BinStatisticBase,
    StatRegistry as StatRegistry,
)

# The quantile engine lives in its own module; re-exported here because
# ``bins.statistics`` is the import path the calculators and tests use.
from ._weighted_quantiles import _as_float as _as_float, bucketed_weighted_percentiles, weighted_percentiles
from .builtins.reductions import RMS, Dispersion, Mean, Median, Percentile, Sum

if TYPE_CHECKING:
    from .arrays import BinsArray
    from .result import BinNDResult


StatisticFunc = Callable[[Any, Any | None], float]

__all__ = [
    "BinStatisticBase",
    "statistic",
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


class PipelineParser:
    """Registry of element-wise transforms and dot-notation query parsing."""

    def __init__(
        self, transforms: dict[str, Callable[[np.ndarray], np.ndarray]], stats: StatRegistry = STAT_REGISTRY
    ) -> None:
        self._transforms = transforms
        self._stats = stats
        self.on_override: Callable[[], None] | None = None
        self.versions: dict[str, Any] = {}

    def known(self, token: str) -> bool:
        """Check whether a token names a registered array transform."""
        return token in self._transforms

    def register(self, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False) -> None:
        """Register a transform after checking for conflicts with existing query definitions."""
        if not overwrite and name in self._transforms:
            raise KeyError(f"Pipeline transform {name!r} is already registered.")
        for registry in DOTTED_REGISTRIES:
            if registry._pipeline is self:
                registry._check_pipeline(transforms={**self._transforms, name: func})
        self._transforms[name] = func
        self.versions[name] = object()
        if overwrite and self.on_override is not None:
            self.on_override()

    def apply(self, arr: np.ndarray, transforms: list[str]) -> np.ndarray:
        """Apply the named array transforms in order, respecting unit handling for SimArray inputs."""
        out = arr
        for t in transforms:
            fn = self._transforms.get(t)
            if fn is None:
                raise KeyError(f"Unknown pipeline transform {t!r}. Known transforms: {sorted(self._transforms)}.")
            if t in self.versions:
                # Registered callbacks may operate in-place. In the SPH path
                # out can still be a direct view of the source snapshot.
                out = out.copy()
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

    @staticmethod
    def split(key: str) -> tuple[str, list[str], str, str | None] | None:
        """Split a query without resolving a backend-specific reduction or transform."""
        core_key, separator, weight = key.partition("@")
        if (separator and not weight) or "@" in weight or any(c.isspace() for c in key):
            return None
        parts = core_key.split(".")
        if len(parts) < 2 or not all(parts):
            return None

        # The dot inside a decimal percentile belongs to the reduction,
        # including after transforms and before an optional @weight.
        if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].lower().startswith(("p", "icdf")):
            parts[-2:] = [parts[-2] + "." + parts[-1]]
        return parts[0], parts[1:-1], parts[-1], weight or None

    @staticmethod
    def canonical_stat(statistic: BinStatisticBase) -> str:
        """Share numerical work for aliases without changing user-defined statistics."""
        if statistic.version != 0:
            return statistic.key
        token = statistic.key.lower()
        if hasattr(statistic, "percentile"):
            prefix = "icdf" if token.startswith("icdf") else "p"
            return prefix + np.format_float_positional(float(statistic.percentile), trim="-")
        from pynbodyext.util.rays import PROJECTION_ALIASES

        return PROJECTION_ALIASES.get(token, token)

    @staticmethod
    def percentile_info(statistic: BinStatisticBase) -> dict[str, Any]:
        """Keep the estimator and level available without interpreting a stored label."""
        if statistic.version != 0 or not hasattr(statistic, "percentile"):
            return {}
        method = "inverted_cdf" if statistic.key.lower().startswith("icdf") else "legacy"
        return {"percentile": statistic.percentile, "method": method}

    def canonical_query(self, key: str) -> str:
        """Canonicalize just the reduction in a registered pipeline query."""
        parsed = self.parse(key)
        if parsed is None:
            return key
        field, transforms, stat, weight = parsed
        core = ".".join((field, *transforms, self.canonical_stat(stat)))
        return core if weight is None else f"{core}@{weight}"

    def parse(self, key: str) -> tuple[str, list[str], BinStatisticBase, str | None] | None:
        """Resolve a pipeline key into field, transforms, statistic and weight or return None."""
        parsed = self.split(key)
        if parsed is None:
            return None
        field, transforms, terminal_token, weight_field = parsed
        stat = self._stats.get(terminal_token)
        if stat is None:
            return None

        for t in transforms:
            if not self.known(t):
                return None

        return field, transforms, stat, weight_field

    def transform_keys(self) -> list[str]:
        """List registered array transform names in sorted order."""
        return sorted(self._transforms.keys())


PIPELINE_PARSER = PipelineParser(_PIPELINE_TRANSFORMS)


def register_pipeline_transform(
    name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
) -> None:
    """Register a named element-wise operation before a per-bin reduction.

    Parameters
    ----------
    name : str
        Transform token in field.transform.statistic queries.
    func : callable
        Map a particle array to an aligned array with compatible units.
    overwrite : bool, default False
        Permit replacing an existing operation. Duplicate registration otherwise
        raises KeyError.

    Returns
    -------
    None
        Registration changes the process-wide query parser.

    See Also
    --------
    statistic : Add a final scalar reduction to the query language.

    Notes
    -----
    The parser applies transforms in written order before reducing values in each
    bin. A transformed mean can differ from applying the same operation after
    averaging. Load the registration before executing or replaying queries.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Register the example transform once.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import register_pipeline_transform, Bin1D
    >>> register_pipeline_transform("example_double", lambda values: values * 2)
    >>> grid = Bin1D("x", edges=[0, 1, 2])(sim)
    >>> np.testing.assert_allclose(grid["mass.example_double.sum"], [8, 10])
    """
    PIPELINE_PARSER.register(name, func, overwrite=overwrite)


# ---------------------------------------------------------------------------
# Registry lookup
# ---------------------------------------------------------------------------


def get_statistic(key: str) -> BinStatisticBase | None:
    """Resolve a registered reduction token to a numerical statistic.

    Parameters
    ----------
    key : str
        Terminal statistic name, optionally including a percentile level.

    Returns
    -------
    BinStatisticBase or None
        An initialized reducer for the matching token, or None when unrecognized.

    See Also
    --------
    parse_pipeline_key : Resolve field, transforms and weights as well.

    Notes
    -----
    A matcher receives only the terminal token. Ambiguous matches raise
    ValueError. Pass a finite values array and an optional weight array to the
    returned reducer, or use a grid query for unit-aware processing.

    Examples
    --------
    Resolve an interpolated percentile by name.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import get_statistic
    >>> q = get_statistic("p25")
    >>> assert q.percentile == 25
    >>> np.testing.assert_allclose(q(np.array([1.0, 3.0]), None), 1.5)
    >>> assert get_statistic("mass.sum") is None
    """
    return STAT_REGISTRY.get(key)


# ---------------------------------------------------------------------------
# Pipeline key parsing
# ---------------------------------------------------------------------------


def parse_pipeline_key(key: str) -> tuple[str, list[str], BinStatisticBase, str | None] | None:
    """Resolve a bin query into its field, transformations, reduction and weight.

    Parameters
    ----------
    key : str
        Query of the form field.transform.statistic@weight. Transforms and weight
        are optional.

    Returns
    -------
    tuple or None
        Field name, ordered transform list, statistic instance and optional weight
        field. Unrecognized syntax or operations give None.

    See Also
    --------
    apply_pipeline : Apply only the ordered transformations.

    Notes
    -----
    Dots separate operations before the terminal statistic, with decimal
    percentile levels kept together. Dots after @ belong to the literal weight
    field. For field names with whitespace, dots or @ use the explicit stat
    accessor. Parsing does not read particles.

    Examples
    --------
    Parse a weighted absolute-velocity percentile without a snapshot.

    >>> from pynbodyext.calculate.bins.statistics import parse_pipeline_key
    >>> field, ops, stat, weight = parse_pipeline_key("vz.abs.p84.5@mass")
    >>> assert (field, ops, stat.percentile, weight) == ("vz", ["abs"], 84.5, "mass")
    >>> assert parse_pipeline_key("mass.sum")[1] == []
    >>> assert parse_pipeline_key("age.mean@mass")[3] == "mass"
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
    """Apply an ordered sequence of registered transforms before reduction.

    Parameters
    ----------
    arr : ndarray
        Input particle values, optionally carrying units.
    transforms : list of str
        Transform names in evaluation order.

    Returns
    -------
    ndarray
        Transformed sample values before grouping. With no operations the input
        itself is returned.

    See Also
    --------
    parse_pipeline_key : Identify transformations from a query string.

    Notes
    -----
    Each transform consumes the previous result. Built-in logarithms use numerical
    values relative to one current unit. Unknown transform names raise KeyError.
    Use the query interface for per-bin aggregation and weights.

    Examples
    --------
    Compute a square root after taking absolute values.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import apply_pipeline
    >>> out = apply_pipeline(np.array([-4.0, 9.0]), ["abs", "sqrt"])
    >>> np.testing.assert_allclose(out, [2, 3])
    """
    return PIPELINE_PARSER.apply(arr, transforms)


def prepare_statistic(
    values: Any, transforms: list[str], statistic: BinStatisticBase, weights: Any, *, borrow_float32: bool = False
) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """Transform in pynbody units, then give the numerical reducers plain floats.

    Logarithms measure the ratio to one current input unit. Only an
    unnormalized sum keeps the weight unit in the result.
    """

    statistic.validate_weight(weights is not None)
    data, w, units = _prepare_support(values, transforms, weights, borrow_float32=borrow_float32)
    return data, w, statistic.output_units(units, getattr(weights, "units", None))


def _prepare_support(
    values: Any, transforms: list[str], weights: Any, *, borrow_float32: bool = False
) -> tuple[np.ndarray, np.ndarray | None, Any]:
    """Share transformed columns and their input units across prevalidated reductions."""

    def column(field: Any) -> np.ndarray:
        # Native scatter promotes each sample to double before arithmetic.
        if borrow_float32 and not transforms and isinstance(field, np.ndarray) and field.dtype == np.float32:
            return np.asarray(field)
        return np.asarray(field, dtype=float)

    units = getattr(values, "units", None)
    data = column(values)
    if transforms:
        transformed = apply_pipeline(SimArray(data, units, copy=False), transforms)
        assert isinstance(transformed, SimArray)
        units = transformed.units
        data = np.asarray(transformed)
    return data, None if weights is None else column(weights), units


# BinNDStatAccessor
# ---------------------------------------------------------------------------


def with_method(statistic: str, method: str | None) -> str:
    """Encode an explicit sample quantile method as a replayable terminal."""
    if method is None:
        return statistic
    if method not in ("legacy", "inverted_cdf"):
        raise ValueError("Choose method='legacy' or 'inverted_cdf'.")
    from .builtins.reductions import InvertedPercentile

    stat = get_statistic(statistic)
    if type(stat) not in (Percentile, Median, InvertedPercentile):
        raise ValueError("A percentile method requires a percentile or median.")
    if method == "legacy" and isinstance(stat, InvertedPercentile):
        raise ValueError("An icdf key requires method='inverted_cdf'.")
    if method == "legacy" or isinstance(stat, InvertedPercentile):
        return statistic
    assert isinstance(stat, (Percentile, Median))
    return "icdf" + np.format_float_positional(float(stat.percentile), trim="-")


_ParsedKey = tuple[str, list[str], BinStatisticBase, str | None]


def resolved_queries(keys: tuple[str, ...], method: str | None) -> list[tuple[str, str, _ParsedKey | None]]:
    """Resolve a batch to requested names, persistent labels and parsed particle queries."""
    return _parse_queries(keys, method, parse_pipeline_key)


def _parse_queries(
    keys: tuple[str, ...], method: str | None, parse: Callable[[str], _ParsedKey | None]
) -> list[tuple[str, str, _ParsedKey | None]]:
    from .builtins.reductions import InvertedPercentile

    if not keys or not all(isinstance(k, str) and k.strip() for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("Supply distinct, nonempty query strings.")
    if method not in (None, "legacy", "inverted_cdf"):
        raise ValueError("Choose method='legacy' or 'inverted_cdf'.")
    result = []
    for key in keys:
        parsed = parse(key)
        label = key
        if parsed is not None:
            field, transforms, stat, weight = parsed
            stat.validate_weight(weight is not None)
            if method and type(stat) in (Median, Percentile, InvertedPercentile):
                mode = with_method(stat.key, method)
                if mode != stat.key:
                    label = ".".join([field, *transforms, mode]) + (f"@{weight}" if weight else "")
                    replacement = get_statistic(mode)
                    assert replacement is not None
                    parsed = field, transforms, replacement, weight
        result.append((key, label, parsed))
    return result


# Importing arrays here would lead back through profiles and the extension registry.
_FieldT = TypeVar("_FieldT", bound="BinsArray")


class BinNDStatAccessor(Generic[_FieldT]):
    """Evaluate explicit per-bin reductions with optional transformations and weights.

    Parameters
    ----------
    owner : BinNDResult
        Live grid providing the particle sample and cached measurements.

    Returns
    -------
    BinNDStatAccessor
        The grid.stat interface returns a measured field when called with a field
        name and reduction.

    See Also
    --------
    parse_pipeline_key : Inspect the string form before evaluation.

    Notes
    -----
    Pass a literal field name to the callable interface when it contains dots or
    other query delimiters. A weight may be a particle field or an aligned array.
    Use method="inverted_cdf" for the lower weighted quantile. Indexing this
    accessor parses a full pipeline key.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.statistics import BinNDStatAccessor
    >>> from pynbodyext.calculate import Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> assert isinstance(grid.stat, BinNDStatAccessor)
    >>> means = grid.stat("mass", "mean", weight="mass")
    >>> np.testing.assert_allclose(means, [2.5, 5])
    >>> np.testing.assert_allclose(grid.stat["mass.sum"], [4, 5])
    """

    def __init__(self, owner: BinNDResult[_FieldT]) -> None:
        self._owner = owner

    def __repr__(self) -> str:
        return f"<BinNDStatAccessor for {self._owner}>"

    def __getitem__(self, key: str) -> _FieldT:
        """Resolve a query key through the grid that owns this statistics accessor."""
        return self._owner[key]

    def __call__(
        self,
        field: str,
        statistic: str,
        *,
        weight: str | Callable[[Any], Any] | Any | None = None,
        transforms: list[str] | None = None,
        method: str | None = None,
    ) -> _FieldT:
        """Evaluate an explicit per-bin statistic and return a cached :class:`BinsArray`.

        Equivalent to ``bins["field.stat"]`` but accepts optional transforms and
        weight::

            bins.stat("mass", "mean", weight="mass")
            bins.stat("vz", "mean", transforms=["abs"])
        """
        result = self._owner._query_service.stat_explicit(
            field, with_method(statistic, method), weight=weight, transforms=transforms
        )
        return cast("_FieldT", result)

    def keys(self) -> list[str]:
        """List representative tokens for registered bin statistics."""
        return STAT_REGISTRY.keys()

    def transform_keys(self) -> list[str]:
        """List the registered transform names available in statistic queries."""
        return PIPELINE_PARSER.transform_keys()

    def _ipython_key_completions_(self) -> list[str]:
        return self.keys()


# ---------------------------------------------------------------------------
# Compatibility shims for old code that imported from this module
# ---------------------------------------------------------------------------


def evaluate_statistic(values: Any, statistic: str, weights: Any | None = None) -> float:
    """Evaluate a registered numerical reduction on one array for compatibility.

    Parameters
    ----------
    values : array-like
        One finite scalar value per sample in a common unit.
    statistic : str
        Terminal reduction key such as "mean".
    weights : array-like, optional
        One numerical weight per value.

    Returns
    -------
    float
        Numerical scalar from the chosen reduction. Unknown tokens raise KeyError.

    See Also
    --------
    get_statistic : Resolve a statistic before evaluation.

    Notes
    -----
    The compatibility helper converts inputs to floating-point arrays, without
    unit conversion or particle selection. Use get_statistic to reuse the reducer
    across several samples. Use bins.stat for the full grid and unit semantics.

    Examples
    --------
    Compute a mass-weighted velocity from values already in km/s.

    >>> from pynbodyext.calculate.bins.statistics import evaluate_statistic
    >>> v = evaluate_statistic([10, 30], "mean", weights=[1, 3])
    >>> assert v == 25
    """
    stat = get_statistic(statistic)
    if stat is None:
        raise KeyError(f"Unknown statistic {statistic!r}.")
    arr = np.asarray(values, dtype=float)
    w = None if weights is None else np.asarray(weights, dtype=float)
    return stat(arr, w)


def is_statistic_name(name: str) -> bool:
    """Test whether a terminal token resolves to a registered reduction.

    Parameters
    ----------
    name : str
        Single statistic token, including aliases and parameterized levels.

    Returns
    -------
    bool
        True if get_statistic resolves the name.

    See Also
    --------
    get_statistic : Retrieve the initialized reduction.

    Notes
    -----
    Lookup checks the current registry. Recognition of a terminal token does not
    establish whether a snapshot supplies the input fields or whether the
    requested weighting is supported.

    Examples
    --------
    Distinguish terminal names from full queries.

    >>> from pynbodyext.calculate.bins.statistics import is_statistic_name
    >>> assert is_statistic_name("p84.5")
    >>> assert not is_statistic_name("p101")
    >>> assert not is_statistic_name("mass.sum")
    """
    return get_statistic(name) is not None


def statistic(
    name: str | None = None,
    *,
    version: int,
    units: str | Callable[[Any, Any], Any] = "input",
    batch: Callable[..., np.ndarray] | None = None,
    sph: Callable[..., np.ndarray] | None = None,
) -> Callable[[Callable[..., float]], Callable[..., float]]:
    """Register a scalar reduction for particle samples within bins.

    Parameters
    ----------
    name : str, optional
        Unique statistic token, defaulting to the function name.
    version : int
        Positive algorithm revision used for recipe identity.
    units : str or callable, default "input"
        Preserve transformed field units, choose "dimensionless", or map field and
        weight units to output units.
    batch : callable, optional
        Vectorized reduction of values, integer bin IDs, weights and cell count to
        one result per cell.
    sph : callable, optional
        Explicit batch implementation for kernel-weighted pairs. Requires a
        weight-aware scalar function.

    Returns
    -------
    callable
        Decorator registering the statistic and returning the original function.

    See Also
    --------
    derived : Build a new field from existing grid measurements.

    Notes
    -----
    Define a function of one values array. A second argument opts into weights and
    receives None on an unweighted call. The scalar wrapper returns NaN for an
    empty input. Register the definition in each execution process and increment
    the version if the formula changes.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Register the example reduction once.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import statistic, Bin1D
    >>> @statistic(version=1)
    ... def example_spread(values):
    ...     return np.ptp(values)
    >>> grid = Bin1D("x", edges=[0, 1, 2])(sim)
    >>> np.testing.assert_allclose(grid["mass.example_spread"].in_units("Msol"), [2, 0])
    """
    if type(version) is not int or version < 1:
        raise ValueError("Statistic version must be a positive integer.")
    if not callable(units) and units not in ("input", "dimensionless"):
        raise ValueError("Use units='input', 'dimensionless' or a unit function.")

    def register(fn: Callable[..., float]) -> Callable[..., float]:
        token = name or fn.__name__
        if not token.isidentifier() or token.lower() == "density":
            raise ValueError(f"Invalid statistic token {token!r}.")
        existing = get_statistic(token)
        if existing is not None:
            if getattr(existing, "definition", None) == (fn, version, units, batch, sph):
                return fn
            raise KeyError(f"Statistic {token!r} is already registered.")
        args = list(inspect.signature(fn).parameters.values())
        if (
            len(args) not in (1, 2)
            or any(a.kind in (a.VAR_POSITIONAL, a.VAR_KEYWORD) for a in args)
            or args[0].kind == args[0].KEYWORD_ONLY
        ):
            raise TypeError("Use statistic(values) or statistic(values, weights).")
        accepts_weight = len(args) == 2
        if sph is not None and not accepts_weight:
            raise ValueError("An SPH statistic must accept weights.")
        revision = version

        class FunctionStatistic(BinStatisticBase):
            example_name = token
            version = revision
            definition = (fn, revision, units, batch, sph)
            sph_batch = staticmethod(sph) if sph is not None else None

            def validate_weight(self, weighted: bool) -> None:
                if weighted and not accepts_weight:
                    raise ValueError(f"Statistic {token!r} does not accept weights.")

            def output_units(self, field_units: Any, weight_units: Any) -> Any:
                if callable(units):
                    return units(field_units, weight_units)
                return Unit("1") if units == "dimensionless" else field_units

            def __call__(self, arr: np.ndarray, weight: np.ndarray | None) -> float:
                # Prepared queries already checked this once. Reject an unsupported
                # weight when a user invokes the registered statistic directly.
                if weight is not None and not accepts_weight:
                    self.validate_weight(True)
                if not len(arr):
                    return np.nan
                if not accepts_weight:
                    return float(fn(arr))
                if args[1].kind == inspect.Parameter.KEYWORD_ONLY:
                    return float(fn(arr, **{args[1].name: weight}))
                return float(fn(arr, weight))

            def vectorized_call(
                self, values: np.ndarray, bins: np.ndarray, weights: np.ndarray | None, nbins: int
            ) -> np.ndarray | None:
                if batch is None:
                    return None
                if weights is not None and not accepts_weight:
                    self.validate_weight(True)
                out = np.asarray(batch(values, bins, weights, nbins), dtype=float)
                if out.shape != (nbins,):
                    raise ValueError(f"Statistic {token!r} must return shape ({nbins},).")
                return np.where(np.bincount(bins, minlength=nbins) > 0, out, np.nan)

        return fn

    return register
