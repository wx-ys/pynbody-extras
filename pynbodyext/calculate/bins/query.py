"""Dispatch direct and grouped measurements on the appropriate bin grid."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np

from pynbodyext.calculate.nodes.base import CalculatorBase

from ._adapters.query_metadata import PROJECTION_TAG, encode_fill
from ._query_cache import ApplyKey, DerivedKey, PipelineStatKey, QueryCache
from ._query_engines import (
    DensityResolver,
    StatPipeline,
    _apply_values,
    callable_cache_token,
    evaluate_derived,
    weight_cache_token,
)
from .arrays import BinsArray
from .columns import filled_column, projected_column
from .extensions import (
    BIN_RESULT_EXTENSIONS,
    BinExtensionRegistry,
    BinQuery,
    _bind_key,
    _definition,
    _resolving,
    describe,
    query_name,
)
from .statistics import _parse_queries

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._stat_core import BinStatisticBase
    from .axes import BinDerivedSpec
    from .model import BinResultModel
    from .result import BinNDResult
    from .statistics import _ParsedKey

__all__ = [
    "ApplyKey",
    "BinQueryService",
    "DerivedKey",
    "DensityResolver",
    "PipelineStatKey",
    "QueryCache",
    "StatPipeline",
]


class BinQueryService:
    """Orchestrates query resolution over a model, using the owner for extensions.

    Parameters
    ----------
    model : BinResultModel
        Binned input and geometry.
    owner : BinNDResult
        Result that owns the resolved arrays.
    diagnostics : object
        Recorder for query activity.
    extensions : registry, optional
        Available derived fields. Defaults to the installed bin extensions.

    See Also
    --------
    QueryCache : Understand the lifetime of computed arrays.
    DensityResolver : Determine normalization by the cell measure.

    Notes
    -----
    Request a batch through `resolve_many` to share statistics. Inspect
    `materialized` for already computed columns and `property_keys` for
    available properties.

    Examples
    --------
    Use the owning result to resolve a statistic with both spellings.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> grid = x(sim)
    >>> import numpy as np
    >>> np.testing.assert_allclose(grid.stat("mass", "sum"), grid["mass.sum"])
    >>> assert grid.cache.num_cached > 0
    """

    def __init__(self, model: BinResultModel, owner: BinNDResult, diagnostics: Any, *, extensions: Any = None) -> None:
        self._model = model
        self._owner = owner
        self._diagnostics = diagnostics
        self._extensions = extensions if extensions is not None else BIN_RESULT_EXTENSIONS
        self._cache = QueryCache()
        self._sparse_integers: dict[str, BinsArray] = {}
        self._groups: dict[Any, Any] = {}
        self._pending: list[str] = []
        self._bound: dict[str, Any] = {}
        self._stat = StatPipeline(model, owner, self._cache)
        self._density = DensityResolver(owner, self._cache, self.resolve)

    @property
    def num_cached_arr(self) -> int:
        """Count cached bin arrays for this grid alone."""
        return self._cache.num_cached

    def keys(self) -> list[str]:
        """List registered property names and cached query names together in sorted order."""
        return sorted(set(self.property_keys()).union(self._cache.names()))

    def materialized(self) -> dict[str, BinsArray]:
        """Return already computed fields with distinct labels for colliding names."""
        return self._cache.materialized()

    def property_keys(self) -> list[str]:
        """List the registered derived fields available on this grid."""
        return self._extensions.property_keys(self._owner)

    def group(self, key: Any, compute: Callable[[], Any]) -> Any:
        """Compute a shared group once per key and reuse it across related field requests."""
        groups = self._groups
        if key not in groups:
            groups[key] = compute()
        return groups[key]

    def clear(self) -> None:
        """Discard grouped computations and cached query results for this grid."""
        self._groups = {}
        self._bound = {}
        self._cache.clear()
        self._sparse_integers.clear()

    def resolve_many(self, keys: tuple[str, ...], *, method: str | None) -> dict[str, BinsArray]:
        """Group compatible particle reductions and dispatch other keys in their selection."""
        from .builtins.reductions import GROUPED_STATISTICS

        groups: dict[tuple[str, tuple[str, ...], str | None], list[tuple[str, str, BinStatisticBase]]] = {}
        resolved = {}
        default_scope = type(self._extensions).query_scope is BinExtensionRegistry.query_scope
        for key, label, parsed in _parse_queries(keys, method, self._extensions.parse_pipeline_key):
            if parsed is None or type(parsed[2]) not in GROUPED_STATISTICS or not default_scope:
                resolved[key] = self._resolve(label, parsed)
                continue
            field, transforms, stat, weight = parsed
            groups.setdefault((field, tuple(transforms), weight), []).append((key, label, stat))
        for (field, pipeline, weight), outputs in groups.items():
            arrays = self._stat._compute_many_validated(
                field,
                list(pipeline),
                [entry[2] for entry in outputs],
                weight=weight,
                query_keys=[entry[1] for entry in outputs],
            )
            for (key, label, _), array in zip(outputs, arrays, strict=True):
                resolved[key] = array
                self._diagnostics.record("query", key=label, scope="particles")
        return {key: resolved[key] for key in keys}

    def resolve(self, key: str | BinQuery[Any]) -> BinsArray:
        """Resolve a named or typed query, sharing axes at the root and geometry at the nearest override."""
        parsed = self._extensions.parse_pipeline_key(key) if isinstance(key, str) else None
        if parsed is not None:
            parsed[2].validate_weight(parsed[3] is not None)
        return self._resolve(key, parsed)

    def _resolve(self, key: str | BinQuery[Any], parsed: _ParsedKey | None) -> BinsArray:
        spec = self._extensions.get_derived_spec(self._owner, key)
        # The default registry derives scope from this same availability check.
        # A custom registry can define its own sharing policy.
        if type(self._extensions).query_scope is BinExtensionRegistry.query_scope:
            scope = spec.scope if spec is not None else "particles"
        else:
            scope = self._extensions.query_scope(self._owner, key)
        if not self._owner.is_root and scope in ("axis", "geometry"):
            owner = self._owner.root if scope == "axis" else self._owner._geometry_owner
            if owner is not self._owner:
                return owner._query_service.resolve(key)

        if parsed is not None:
            field, transforms, terminal_stat, weight_field = parsed
            result = self._stat._compute_validated(field, transforms, terminal_stat, weight_field, str(key))
            self._diagnostics.record("query", key=key, scope=scope)
            return result

        density_base = self._density.strip(key) if isinstance(key, str) else None
        if density_base is not None:
            return self._density.resolve(str(key), density_base)

        if isinstance(key, BinQuery) and (spec is None or not spec.parameterized):
            _definition(key)
        if spec is None:
            self._unknown_query(key)
        name = query_name(key)
        cache_key = DerivedKey(scope, name)
        cached = self._cache.get(cache_key)
        if cached is not None:
            if isinstance(key, BinQuery):
                _definition(key)
            return cached

        bound = self._bound
        with _resolving(name, self._pending, bound):
            recipe = _bind_key(key, (), bound) if spec.parameterized else None
            arr = evaluate_derived(self._owner, spec, self._model, name=name, recipe=recipe)
        if bound is self._bound:  # A callback may have replaced an upstream definition.
            self._cache.put(cache_key, arr)
        self._diagnostics.record("query", key=name, scope=scope)
        return arr

    def wrap(self, values: Any, *, name: str, field: str | None = None, mode: str | None = None) -> BinsArray:
        """Attach a field name, source and measurement mode to values on the owning grid."""
        return BinsArray(self._owner, values, name=name, field=field, mode=mode)

    def compute_query(self, key: str | BinQuery[Any]) -> BinsArray:
        """Evaluate a query on this grid without consulting the cache."""
        spec = self._extensions.get_derived_spec(self._owner, key)
        if spec is None:
            self._unknown_query(key)
        recipe = _bind_key(key, (), {}) if spec.parameterized else None
        return evaluate_derived(self._owner, spec, self._model, name=query_name(key), recipe=recipe)

    def _unknown_query(self, key: str | BinQuery[Any]) -> NoReturn:
        # Availability was already checked on this result. Only look up the declaration.
        try:
            info = describe(key)
        except KeyError:
            pass
        else:
            raise KeyError(
                f"Bin query {key!r} is unavailable on {tuple(axis.prop for axis in self._owner.axes)}. "
                f"Required axis: {info.get('axis')}, ndim: {info.get('ndim')}."
            )
        raise KeyError(
            f"Unknown BinND query {key!r}. "
            "Use 'field.stat' syntax (e.g. 'mass.sum') for particle statistics. "
            "For axis properties use bins.axes['r'].center."
        )

    def compute_derived(self, spec: BinDerivedSpec) -> BinsArray:
        """Evaluate a registered derived field using its definition and this grid's model."""
        return evaluate_derived(self._owner, spec, self._model)

    def stat_pipeline(
        self,
        field: str,
        transforms: list[str],
        terminal_stat: Any,
        *,
        weight: str | Callable[[Any], Any] | Any | None = None,
        query_key: str | None = None,
    ) -> BinsArray:
        """Run the field transforms and terminal reduction through the statistic cache."""
        return self._stat.compute(field, transforms, terminal_stat, weight=weight, query_key=query_key)

    def stat_explicit(
        self,
        field: str,
        statistic: str,
        weight: str | Callable[[Any], Any] | Any | None = None,
        transforms: list[str] | None = None,
    ) -> BinsArray:
        """Look up a statistic by name and apply it with the requested transforms and weights."""
        stat_obj = self._extensions.get_statistic(statistic)
        if stat_obj is None:
            raise KeyError(f"Unknown statistic {statistic!r}.")
        return self.stat_pipeline(field, transforms or [], stat_obj, weight=weight)

    def apply(
        self,
        query: Callable[[Any], Any] | CalculatorBase[Any, Any],
        *,
        name: str | None = None,
        empty: float = np.nan,
        vectorized: bool = False,
        _prepare: bool = False,
    ) -> BinsArray:
        """Evaluate a callable or calculator over bin members and return the resulting field."""
        digest = query._checked_signature().hash if isinstance(query, CalculatorBase) else None
        token = (CalculatorBase, digest) if digest is not None else callable_cache_token(query)
        fill = None if np.isnan(empty) else empty.item() if isinstance(empty, np.generic) else empty
        # Python compares 0, 0.0 and -0.0 equal. Their dtypes and saved
        # representations differ, so keep the scalar spelling in the key.
        if fill is not None:
            token = (token, encode_fill(fill))
        cache_key = ApplyKey(token, name, fill, vectorized)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        scalar = digest is not None and not vectorized and name is None
        sparse = self._sparse_integers.get(digest) if digest is not None and scalar else None
        if sparse is None:
            values = _apply_values(
                self._model, self._owner, query, None if scalar and fill is None else empty, vectorized
            )
            if scalar and digest is not None and fill is None and values.ndim == 1 and values.dtype.kind in "iu":
                assert self._model.bin_indptr is not None
                offsets = self._model.bin_indptr
                if np.any(offsets[1:] == offsets[:-1]):
                    sparse = BinsArray._from_values(self._owner, values, name=None, field=None, mode=None, copy=False)
                    sparse.flags.writeable = False
                    self._sparse_integers[digest] = sparse
        if sparse is not None:
            if _prepare:
                return sparse
            assert self._model.bin_indptr is not None
            occupied = (np.diff(self._model.bin_indptr) > 0).reshape(self._model.shape_bins)
            values = filled_column(sparse, occupied, fill)
        result_name = str(name or getattr(query, "name", None) or getattr(query, "__name__", "apply"))
        provenance = {}
        if digest is not None and (values.ndim == 1 or sparse is not None) and values.dtype.kind in "biufc":
            provenance["per_bin"] = (PROJECTION_TAG, digest, None, encode_fill(cache_key.empty))
        result = BinsArray(self._owner, values, name=result_name, provenance=provenance)
        self._cache.put(cache_key, result)
        self._diagnostics.record("apply", name=name, query=repr(query), vectorized=vectorized)
        return result

    def project_calculator(self, encoded: tuple[Any, ...]) -> BinsArray:
        """Materialize a requested representation so that a saved live grid retains it."""
        key = ApplyKey(encoded, None, None, False)
        field = self._cache.get(key)
        if field is None:
            field = projected_column(self._owner, encoded)
            self._cache.put(key, field)
        return field

    def measured_calculator(self, digest: str) -> BinsArray:
        """Retrieve an active scalar request without re-entering a restored frame."""
        if digest in self._sparse_integers:
            return self._sparse_integers[digest]
        field = self._cache.get(ApplyKey((CalculatorBase, digest), None, None, False))
        if field is None:
            raise KeyError("Calculator column was not measured in the source frame.")
        return field

    weight_cache_token = staticmethod(weight_cache_token)
    callable_cache_token = staticmethod(callable_cache_token)

    def cache_report(self) -> dict[str, Any]:
        """Report local cached queries, root-wide subset count and total cached queries."""
        owner = self._owner
        return {"queries": self._cache.num_cached, "subresults": owner.nsubs, "total_queries": owner.cache.total_cached}

    def query_report(self) -> list[dict[str, Any]]:
        """Return a copy of the recorded query event list."""
        return list(self._diagnostics.diagnostics)

    def invalidate_measure_dependent_cache(self) -> tuple[int, list[str]]:
        """Clear grouped results and invalidate cached derived fields outside particle scope."""
        self._groups = {}
        self._bound = {}
        return self._cache.invalidate_measure_dependent()
