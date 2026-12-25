"""The three ways a binned query is answered, and the helpers they share.

``StatPipeline`` reduces particle arrays to per-bin values (a vectorised statistic
first, a per-bin loop when the statistic cannot be vectorised); ``DensityResolver``
answers the ``.density`` suffix as a numerator over the cell measure;
``ApplyComposer`` runs a callable per bin, or once over the bin index.  Each owns
its cache reads and writes through the shared :class:`~._query_cache.QueryCache`.

They are separate from ``query.py`` (the service) so that "how is a statistic
computed" does not require reading the dispatcher, and so the service stays a short
list of which engine answers which spelling.
"""

from __future__ import annotations

from hashlib import blake2b
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray
from pynbody.units import NoUnit, UnitsException, has_unit

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.runtime.options import RunOptions
from pynbodyext.util.arrays import array_unit_context, array_unit_source, has_negative_weight, scaled_values
from pynbodyext.util.deps import _native_symbol

from ._query_cache import ApplyKey, DerivedKey, PipelineStatKey, QueryCache
from .arrays import BinsArray
from .extensions import density_base, density_numerator

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.runtime.context import ExecutionContext

    from .model import BinResultModel
    from .registries import BinDerivedSpec
    from .result import BinNDResult


# Minimal RunOptions for per-bin apply loops: no cache, no progress, no perf,
# no observer.  Created once and reused across all apply() calls.
_BATCH_RUN_OPTIONS: RunOptions = RunOptions(
    cache=False, progress=False, perf_time=False, perf_memory=False, observe=False
)


def scoped_bin_calculator(query: CalculatorBase, parent: ExecutionContext) -> Callable[[Any], Any]:
    """Prepare a per-subset call that restores the current eager Pipeline frame."""
    node_key = query.to_signature().cache_key()

    def run_one(subset: Any) -> Any:
        return parent.engine.run_light(
            query,
            subset,
            _BATCH_RUN_OPTIONS,
            _precomputed_node_sig=node_key,
            _pipeline_parent=parent,
        )

    return run_one


def _readonly(value: Any) -> np.ndarray:
    array = value.view(SimArray if isinstance(value, SimArray) else np.ndarray)
    array.flags.writeable = False
    return array


class _DerivedInputs:
    """Declared particle columns and grid dependencies for a local measurement."""

    def __init__(self, model: Any, spec: BinDerivedSpec) -> None:
        self.axes = model.axes
        self.ndim = model.ndim
        self.shape_bins = model.shape_bins
        self.nbins = model.nbins
        self._fields = {key: _readonly(model[key]) for key in spec.requires}
        if spec.particles:
            valid = model.valid_mask
            self.particles = {key: _readonly(model.sim[key][valid]) for key in spec.particles}
            self.particle_bin = _readonly(model.particle_bin[valid])

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._fields:
            raise KeyError(f"Undeclared dependency {key!r}. Add it to requires.")
        return self._fields[key]


def evaluate_derived(
    owner: BinNDResult, spec: BinDerivedSpec, model: Any, *, name: str | None = None, recipe: Any = None
) -> BinsArray:
    """Run a declared field, a trusted scientific kernel, or a legacy callback."""
    name = name or spec.name
    if spec.signature is None:
        values = spec.func(model)
        result = values if isinstance(values, BinsArray) else BinsArray(owner, values, name=name)
    else:
        if spec.raw:
            for key in spec.requires:
                owner[key]
            context: Any = owner
        else:
            context = _DerivedInputs(model, spec)
        kwargs = dict(recipe[3]) if recipe else {}
        values = spec.func(context, **kwargs)
        if np.shape(values) != model.shape_bins:
            raise ValueError(f"Derived query {name!r} returned shape {np.shape(values)}, expected {model.shape_bins}.")
        info = dict(getattr(values, "provenance", {}))
        if recipe:
            info["bin_query"] = recipe
        result = BinsArray(owner, values, name=name, provenance=info)
    if result.shape[: model.ndim] != model.shape_bins:
        raise ValueError(
            f"Derived query {name!r} returned shape {result.shape!r}; "
            f"leading dimensions must match the bin grid {model.shape_bins!r}."
        )
    return result


class _CallableToken:
    """Keep the callable alive as long as its cached result, even for unhashable objects."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _CallableToken) and self.value is other.value

    def __hash__(self) -> int:
        return id(self.value)


def _weight_column(weight: Any, size: int) -> Any:
    """Validate metadata before indexing, hashing or coercing a weight array."""
    if np.ma.is_masked(weight):
        raise ValueError("A weight array cannot be masked. Supply explicit zero weights for omitted samples.")
    column = array_unit_source(weight)
    if not hasattr(column, "shape"):
        column = np.asarray(column)
    if column.shape != (size,) or column.dtype.kind not in "biuf":
        raise ValueError("Supply one weight per particle as a real array.")
    return column


def weight_cache_token(weight: str | Callable[[Any], Any] | Any | None) -> Any:
    """Key a weight by field name, callable identity or a digest of array values and units."""
    if weight is None or isinstance(weight, str):
        return weight
    if isinstance(weight, CalculatorBase):
        return ("calculator", callable_cache_token(weight))
    if callable(weight):
        return ("callable", _CallableToken(weight))
    # An array is mutable and may be a temporary view. Include the physical
    # unit and hash the numerical values without keeping particle data alive.
    values = np.ascontiguousarray(weight, dtype=float)
    digest = blake2b(values.data, digest_size=16)
    digest.update(str(getattr(weight, "units", None)).encode())
    return ("array", digest.hexdigest())


def callable_cache_token(query: Any) -> Any:
    """Use a query's callable signature method when available and otherwise track its identity."""
    if isinstance(query, CalculatorBase):
        return query._checked_signature().cache_key()
    signature = getattr(query, "signature", None)
    if callable(signature):
        return signature()
    return _CallableToken(query)


def _native_percentile() -> Callable[..., np.ndarray | None] | None:
    """Support both optional and older builds of the native extension."""
    return _native_symbol("bin_percentile")


def _indexed_percentile(model: BinResultModel, values: Any, weights: Any, percentile: float) -> np.ndarray | None:
    """Follow the existing CSR permutation without materialising reordered columns."""
    rows, offsets = model.bin_data, model.bin_indptr
    if rows is None or offsets is None or not len(rows):
        return None
    if any(a.dtype != np.intp or not a.flags.aligned for a in (rows, offsets)):
        return None
    for field in (values, weights):
        if field is not None and (
            type(field) not in (np.ndarray, SimArray)
            or field.shape != (len(model.sim),)
            or field.dtype not in (np.float32, np.float64)
            or not field.flags.aligned
        ):
            return None
    if _native_percentile() is None:
        return None
    kernel = _native_symbol("bin_percentile_indexed")
    if kernel is None:
        return None
    return kernel(np.asarray(values), offsets, percentile, None if weights is None else np.asarray(weights), rows)


class StatPipeline:
    """Compute a per-bin statistic (vectorised fast path, then per-bin fallback).

    Parameters
    ----------
    model : BinResultModel
        Membership and input data for each cell.
    owner : BinNDResult
        Result to attach to output arrays.
    cache : QueryCache
        Shared store of resolved queries.

    See Also
    --------
    BinQueryService : Request statistics through the public result.

    Notes
    -----
    Use `compute_many` for compatible statistics of the same source field.
    Weights, units and empty-bin behavior depend on the selected statistic.

    Examples
    --------
    Compute a mass-weighted mean x position in one cell.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> import numpy as np
    >>> grid = Bin1D("x", 0, 3, 1)(sim)
    >>> value = grid.stat("x", "mean", weight="mass")
    >>> np.testing.assert_allclose(value, [(0.5 * 2 + 1.5 * 4 + 2.5 * 6) / 12])
    """

    def __init__(self, model: BinResultModel, owner: BinNDResult, cache: QueryCache) -> None:
        self._model = model
        self._owner = owner
        self._cache = cache

    def compute(
        self,
        field: str,
        transforms: list[str],
        terminal_stat: Any,
        *,
        weight: str | Callable[[Any], Any] | Any | None = None,
        query_key: str | None = None,
    ) -> BinsArray:
        """Resolve a cached or newly computed reduction of the transformed field with optional weights."""
        from .statistics import PIPELINE_PARSER, Median, Percentile, prepare_statistic

        stat_key = terminal_stat.key
        if weight is not None and not isinstance(weight, str) and not callable(weight):
            weight = _weight_column(weight, len(self._model.sim))
        token = weight_cache_token(weight)
        if callable(weight):
            token = self._cache.weight_function(token)
        key = PipelineStatKey(field, tuple(transforms), PIPELINE_PARSER.canonical_stat(terminal_stat), token)
        label = query_key or key.label(stat_key)
        cached = self._cache.statistic(key, label, stat_key)
        if cached is not None:
            return cached

        values, weights = self._particles(field, weight)
        if weights is not None and type(terminal_stat) in (Percentile, Median):
            # Check the selected particles before a native percentile kernel
            # can silently discard negatives. Leave signed totals to Sum.
            if has_negative_weight(weights, selected=self._model.valid_mask):
                raise ValueError("Weight values must be nonnegative.")
        out = None
        if not transforms and type(terminal_stat) in (Percentile, Median):
            out = _indexed_percentile(self._model, values, weights, terminal_stat.percentile)
        if out is None:
            # Transforms and custom statistics consume selected values in CSR order.
            indices = self._model.bin_data
            assert indices is not None
            data, w, units = prepare_statistic(
                values[indices], transforms, terminal_stat, None if weights is None else weights[indices]
            )
            out = self._reduce(terminal_stat, data, w)
        else:
            units = terminal_stat.output_units(getattr(values, "units", None), getattr(weights, "units", None))
        # Only the built-in percentiles guarantee a fresh numerical output.
        # Custom reducers may return views into the input or their own state.
        result = BinsArray._from_values(
            self._owner,
            out,
            name=label,
            field=field,
            mode=stat_key,
            copy=type(terminal_stat) not in (Percentile, Median),
            provenance=PIPELINE_PARSER.percentile_info(terminal_stat),
        )
        result.units = units
        result.sim = getattr(values, "sim", None)
        self._cache.put(key, result)
        return result

    def compute_many(
        self, field: str, transforms: list[str], terminals: list[Any], *, weight: str | None, query_keys: list[str]
    ) -> list[BinsArray]:
        """Reduce each uncached built-in once on a shared transformed sample."""
        from .builtins.reductions import grouped_statistics
        from .statistics import PIPELINE_PARSER, Mean, prepare_statistic

        keys = [
            PipelineStatKey(field, tuple(transforms), PIPELINE_PARSER.canonical_stat(stat), weight)
            for stat in terminals
        ]
        pending: dict[PipelineStatKey, tuple[Any, str]] = {}
        for key, stat, name in zip(keys, terminals, query_keys, strict=True):
            if self._cache.get(key) is None:
                pending.setdefault(key, (stat, name))
        if pending:
            model = self._model
            rows = model.bin_data
            assert rows is not None and model.particle_bin is not None
            values, weights = self._particles(field, weight)
            selected = None if weights is None else weights[rows]
            # Mean preserves transformed units. Each reducer declares the
            # resulting units separately (sum, variance and skewness differ).
            data, w, units = prepare_statistic(values[rows], transforms, Mean("mean"), selected)
            stats = [stat for stat, _ in pending.values()]
            for stat in stats:
                stat.validate_weight(weight is not None)
            reduced = grouped_statistics(stats, data, model.particle_bin[rows], w, model.nbins)
            for (key, (stat, name)), out in zip(pending.items(), reduced, strict=True):
                result = BinsArray._from_values(
                    self._owner,
                    out,
                    name=name,
                    field=field,
                    mode=stat.key,
                    copy=False,
                    provenance=PIPELINE_PARSER.percentile_info(stat),
                )
                result.units = stat.output_units(units, getattr(weights, "units", None))
                result.sim = getattr(values, "sim", None)
                self._cache.put(key, result)
        answers = []
        for key, stat, name in zip(keys, terminals, query_keys, strict=True):
            arr = self._cache.statistic(key, name, stat.key)
            assert arr is not None
            answers.append(arr)
        return answers

    def _particles(self, field: str, weight: str | Callable[[Any], Any] | Any | None) -> tuple[Any, np.ndarray | None]:
        """The sampled array and the weight array (if any), in the snapshot's units."""
        model = self._model
        values = model.sim[field]
        if isinstance(weight, str):
            weights: np.ndarray | None = model.sim[weight]
        elif callable(weight):
            weights = weight(model.sim)
        else:
            weights = weight
        if isinstance(weight, str) or callable(weight):
            weights = _weight_column(weights, len(model.sim))
        return values, weights

    def _reduce(self, terminal_stat: Any, values: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        """One value per bin: the vectorised call when the statistic has one, else a loop."""
        from .builtins.reductions import RMS, Dispersion, Mean, grouped_statistics
        from .statistics import Median, Percentile

        model = self._model
        assert model.particle_bin is not None
        assert model.bin_indptr is not None
        assert model.bin_data is not None
        if type(terminal_stat) in (Mean, Dispersion, RMS):
            return grouped_statistics(
                [terminal_stat], values, model.particle_bin[model.bin_data], weights, model.nbins
            )[0]
        if len(values):
            # The built-ins already have contiguous groups in CSR order. Avoid
            # gathering another bin ID per particle. Subclasses own their formula.
            if (
                type(terminal_stat) in (Percentile, Median)
                and values.ndim == 1
                and values.dtype == float
                and values.flags.aligned
                and (weights is None or (weights.ndim == 1 and weights.flags.aligned))
                and model.bin_indptr.dtype == np.intp
            ):
                kernel = _native_percentile()
                if kernel is not None:
                    result = kernel(values, model.bin_indptr, terminal_stat.percentile, weights)
                    if result is not None:
                        return result
            vectorised = terminal_stat.vectorized_call(values, model.particle_bin[model.bin_data], weights, model.nbins)
            if vectorised is not None:
                return vectorised

        out = np.full(model.nbins, np.nan, dtype=float)
        for index in np.flatnonzero(model.bin_indptr[1:] != model.bin_indptr[:-1]):
            start = int(model.bin_indptr[index])
            stop = int(model.bin_indptr[index + 1])
            out[index] = terminal_stat(values[start:stop], None if weights is None else weights[start:stop])
        return out


class DensityResolver:
    """Resolve ``<field>.density`` queries to the canonical ``<field>.sum.density``.

    Parameters
    ----------
    owner : BinNDResult
        Result that supplies bin geometry and field metadata.
    cache : QueryCache
        Per-result cache for the canonical density.
    resolve_query : callable
        Obtain the summed numerator and cell measure by name.

    Returns
    -------
    BinsArray
        Density in numerator units divided by cell measure units.

    See Also
    --------
    BinQueryService : Resolve the request through the owning result.

    Notes
    -----
    For an additive field q, density in cell j is sum(q_i) / measure_j.
    A surface density requires an area and a volume density requires a
    volume. Inspect non-finite values where the measure vanishes.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> bins = x(sim)
    >>> import numpy as np
    >>> np.testing.assert_allclose(bins["mass.density"], bins["mass.sum"] / bins["measure"])
    """

    strip = staticmethod(density_base)

    def __init__(self, owner: BinNDResult, cache: QueryCache, resolve_query: Callable[[str], BinsArray]) -> None:
        self._owner = owner
        self._cache = cache
        self._resolve_query = resolve_query

    @staticmethod
    def canonical(base_field: str) -> str:
        """Normalize a density query to the field's sum followed by the density suffix."""
        if base_field.endswith(".sum"):
            return f"{base_field}.density"
        return f"{base_field}.sum.density"

    def resolve(self, key: str, base_field: str) -> BinsArray:
        """Reuse or compute the bin sum divided by the bin measure under its canonical density key."""
        canonical_key = self.canonical(base_field)
        cache_key = DerivedKey("derived", canonical_key)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        numerator = self._resolve_query(density_numerator(base_field))
        measure = self._resolve_query("measure")
        # A unitless measure divides as a plain array, so the result has no NoUnit.
        denominator: np.ndarray = (
            np.asarray(measure) if isinstance(getattr(measure, "units", None), NoUnit) else measure
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            result_arr = numerator / denominator

        result = BinsArray(self._owner, result_arr, name=canonical_key, field=base_field, mode="density")
        self._cache.put(cache_key, result)
        return result


class ApplyComposer:
    """Evaluate a query (callable or calculator) per bin into a :class:`BinsArray`."""

    def __init__(self, model: BinResultModel, owner: BinNDResult, cache: QueryCache, diagnostics: Any) -> None:
        self._model = model
        self._owner = owner
        self._cache = cache
        self._diagnostics = diagnostics

    def apply(
        self,
        query: Callable[[Any], Any] | CalculatorBase[Any, Any],
        *,
        name: str | None = None,
        empty: float = np.nan,
        vectorized: bool = False,
    ) -> BinsArray:
        model = self._model
        cache_key = ApplyKey(callable_cache_token(query), name, None if np.isnan(empty) else empty, vectorized)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        if vectorized:
            assert model.particle_bin is not None
            if isinstance(query, CalculatorBase):
                raise TypeError("vectorized=True requires a plain callable, not a CalculatorBase.")
            raw = query(model.sim, model.particle_bin)  # type: ignore[call-arg]
            values = self._assemble([raw], empty, vectorized=True)
            if values.shape != (model.nbins,):
                raise TypeError(f"Vectorized apply callable must return shape ({model.nbins},), got {values.shape}.")
        else:
            values = self._value_nonvectorized(query, empty)

        result_name = str(name or getattr(query, "name", None) or getattr(query, "__name__", "apply"))
        result = BinsArray(self._owner, values, name=result_name)
        self._cache.put(cache_key, result)
        self._diagnostics.record("apply", name=name, query=repr(query), vectorized=vectorized)
        return result

    def _value_nonvectorized(self, query: Callable[[Any], Any] | CalculatorBase[Any, Any], empty: float) -> np.ndarray:
        if isinstance(query, CalculatorBase):
            parent = self._owner.root._eager_context
            if parent is not None:
                return self._per_bin(scoped_bin_calculator(query, parent), empty)
            with query.batch(_BATCH_RUN_OPTIONS) as run_one:
                return self._per_bin(run_one, empty)
        return self._per_bin(query, empty)

    def _per_bin(self, run: Callable[[Any], Any], empty: float) -> np.ndarray:
        """Call *run* once per non-empty bin; every output must have the same shape."""
        model = self._model
        assert model.bin_indptr is not None
        assert model.bin_data is not None
        outputs: list[Any] = [None] * model.nbins
        for index in range(model.nbins):
            start = int(model.bin_indptr[index])
            stop = int(model.bin_indptr[index + 1])
            if start == stop:
                continue
            outputs[index] = run(model.sim[model.bin_data[start:stop]])
        return self._assemble(outputs, empty)

    def _assemble(self, outputs: list[Any], empty: float, *, vectorized: bool = False) -> np.ndarray:
        """Keep units and missing components before stacking scalar or vector observations."""
        unit = None
        bare = False
        sample_shape: tuple[int, ...] | None = None
        context = dict(self._model.sim.conversion_context())
        for index, value in enumerate(outputs):
            if value is None:
                continue
            source = array_unit_context(value, context)
            arr = np.asarray(source)
            if sample_shape is None:
                sample_shape = arr.shape
            elif arr.shape != sample_shape:
                raise TypeError(f"Inconsistent output shape from query: expected {sample_shape}, got {arr.shape}.")
            if np.ma.is_masked(value):
                arr = np.where(np.ma.getmaskarray(value), np.nan, arr)
            if has_unit(source):
                if unit is None:
                    unit = source.units
                elif unit != source.units:
                    try:
                        scale = source.units.ratio(unit, **context)
                    except UnitsException as exc:
                        raise ValueError("Incompatible units in per-bin apply results.") from exc
                    arr = scaled_values(arr, scale)
            elif not (np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).all()):
                bare = True
            if bare and unit is not None:
                raise ValueError("Cannot combine values with and without units in per-bin apply results.")
            outputs[index] = arr
        if vectorized:
            result = np.asarray(outputs[0])
        else:
            fill = np.full(sample_shape or (), empty)
            result = np.array([out if out is not None else fill for out in outputs])
        return SimArray(result, unit, sim=self._model.sim) if unit is not None else result
