"""Binned-result objects and derived properties.

This module defines :class:`BinNDResult` (and its sub-result :class:`SubBinNDResult`),
the object returned by :class:`~.nodes.Bin1D`/:class:`~.nodes.BinND`.  It exposes
string queries (``bins["mass.sum"]``), pipeline-statistics access (``bins.stat``),
per-bin :meth:`~BinNDResult.apply`, geometry helpers (``centers``/``measure``/``axis``),
family sub-results (``gas``/``dm``/``star``), and the derived-property registry
(``BinNDResult.derived``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, overload

import numpy as np
from pynbody.family import get_family
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.store.codec import BinValue
from pynbodyext.util.arrays import get_array

from .accessors import BinParticlesAccessor
from .archive import encode_bins
from .axes import BinAxisAccessor, BinDerivedCondition, BinDerivedFunc, BinMeasureResolver, axis_matches
from .extensions import BIN_RESULT_EXTENSIONS, BinExtensionRegistry
from .geometry import BinGeometry
from .model import BinResultModel
from .plot import BinPlotMixin
from .query import BinQueryService
from .selectors import is_int_sequence
from .sph_render import BinSphRenderMixin
from .statistics import BinNDStatAccessor
from .subresults import SELECTOR_TYPES, BinSubresultStore

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.family import Family
    from pynbody.filt import Filter

    from pynbodyext.calculate.nodes.filters import FilterBase
    from pynbodyext.calculate.runtime.context import ExecutionContext

    from .arrays import BinsArray
    from .axes import BinAxis
    from .nodes import BinND


def _is_sim_like(value: Any) -> bool:
    return isinstance(value, SimSnap)


class BinsResultEngine:
    def __init__(self) -> None:
        self.diagnostics: list[dict[str, Any]] = []

    def record(self, event: str, **payload: Any) -> None:
        self.diagnostics.append({"event": event, **payload})


class _CSRBinsView:
    """Backward-compatible list-like view over CSR bin→particle storage.

    Allows existing ``bins.particles_at_bin``
    patterns to keep working while internal code uses the raw CSR arrays
    ``bin_data`` / ``bin_indptr`` directly.
    """

    __slots__ = ("_data", "_indptr")

    def __init__(self, data: np.ndarray, indptr: np.ndarray) -> None:
        self._data = data
        self._indptr = indptr

    def __len__(self) -> int:
        return len(self._indptr) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self._data[self._indptr[i] : self._indptr[i + 1]]

    def __iter__(self):
        for i in range(len(self)):
            yield self._data[self._indptr[i] : self._indptr[i + 1]]


@dataclass(slots=True)
class BinCacheView:
    """Cache / query diagnostics for a binned result.

    Available as ``result.cache`` so the four diagnostic entry points live in
    one place instead of on the main facade.
    """

    _owner: Any

    def report(self) -> dict[str, Any]:
        """Cache hit/miss/store counters for this result."""
        return self._owner._query_service.cache_report()

    def queries(self) -> list[dict[str, Any]]:
        """Per-query diagnostics (key, node, timing)."""
        return self._owner._query_service.query_report()

    @property
    def num_cached(self) -> int:
        """Number of query arrays cached on this result."""
        return self._owner._query_service.num_cached_arr

    @property
    def total_cached(self) -> int:
        """Total cached query arrays including nested sub-results."""
        return self._owner._subresults.total_cached_arr()


@dataclass(slots=True)
class BinQueriesView:
    """Catalog and explicit evaluation of the per-bin queries a result offers.

    Available as ``result.queries``; groups the former flat ``keys()`` /
    ``property_keys()`` / ``stat_explicit()`` / ``apply()`` surface.
    """

    _owner: Any

    def names(self) -> list[str]:
        """All available query keys (e.g. ``"mass.sum"``, ``"density"``)."""
        return self._owner._query_service.keys()

    def properties(self) -> list[str]:
        """Registered derived-property query keys."""
        return self._owner._query_service.property_keys()

    def explicit(
        self,
        field: str,
        statistic: str,
        weight: str | Callable[[Any], Any] | Any | None = None,
        transforms: list[str] | None = None,
    ) -> BinsArray:
        """Compute a per-bin statistic explicitly (equivalent to ``bins["field.stat"]``)."""
        return self._owner._stat_explicit(field, statistic, weight=weight, transforms=transforms)

    def apply(
        self,
        query: Callable[[Any], Any] | CalculatorBase[Any, Any],
        *,
        name: str | None = None,
        empty: float = np.nan,
        vectorized: bool = False,
    ) -> BinsArray:
        """Evaluate *query* on each bin's particle subset."""
        return self._owner._apply(query, name=name, empty=empty, vectorized=vectorized)


class BinNDResult(BinPlotMixin, BinSphRenderMixin, BinValue):
    """A binned (1-D / N-D) result over a simulation snapshot.

    Returned by calling :class:`~.nodes.Bin1D` or :class:`~.nodes.BinND` on a
    simulation, or by :meth:`run`.  Supports string queries to compute per-bin
    quantities, family/mask sub-results, and axis geometry.

    Examples
    --------
    >>> import pynbody
    >>> sim = pynbody.new(dm=6)
    >>> sim["r"] = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    >>> sim["mass"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    >>> bins = Bin1D("r", vmin=0, vmax=6, nbins=3)(sim)
    >>> bins.shape_bins
    (3,)
    >>> bins["count"].tolist()
    [2, 2, 2]
    >>> bins["mass.sum"].tolist()
    [3.0, 7.0, 11.0]
    >>> bins.centers.tolist()
    [1.0, 3.0, 5.0]

    Sub-results are selected with a bool mask or family::

    >>> mask = sim["r"] > 3.0
    >>> sub = bins[mask]
    >>> sub["count"].tolist()
    [0, 0, 2]

    A query computes a per-bin statistic against the axis measure::

    >>> bins["density"].shape_bins
    (3,)

    Implementation
    --------------
    This class is a *composition root*: it owns the axis model and forwards to the
    collaborators that do the work, so a reader looking for behaviour should follow
    the attribute rather than look for a method here.

    - :attr:`_model` (:class:`~.model.BinResultModel`) — the state every view shares
    - :attr:`_query_service` (:class:`~.query.BinQueryService`) — the query language,
      statistics and the per-result cache
    - :attr:`_geometry` (:class:`~.geometry.BinGeometry`) — edges, centres, widths,
      per-axis measures
    - :attr:`_subresults` (:class:`~.subresults.BinSubresultStore`) — family / mask
      sub-results
    - :attr:`_measure_resolver` (:class:`~.axes.BinMeasureResolver`) — per-instance
      measure-type overrides, invalidated through
      :meth:`_invalidate_measure_dependent_caches`
    - :attr:`_extensions` (:class:`~.extensions.BinExtensionRegistry`) — the
      transforms and derived properties this class's queries accept

    The drawing helpers come from :class:`~.plot.BinPlotMixin` and the smoothed
    queries from :class:`~.sph_render.BinSphRenderMixin`; both are adapters that
    defer their heavy imports to the call, so importing this module stays free of
    matplotlib (``tests/test_bins_import_weight.py``).
    """

    _SHARED_SCOPES: ClassVar[set[str]] = {"axis", "geometry"}
    _extensions: ClassVar[BinExtensionRegistry] = BIN_RESULT_EXTENSIONS
    _model: BinResultModel
    _query_service: BinQueryService
    _geometry: BinGeometry
    _measure_resolver: BinMeasureResolver
    _subresults: BinSubresultStore

    def __init__(
        self,
        *,
        model: BinResultModel | None = None,
        sim: Any = None,
        source_sim: Any = None,
        axes: tuple[BinAxis, ...] | None = None,
        bin_data: np.ndarray | None = None,
        bin_indptr: np.ndarray | None = None,
        particle_bin: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        calculator: BinND | None = None,
        scope_signature: Any = None,
        parent: BinNDResult | None = None,
    ) -> None:
        if model is None:
            # Constructed from raw pieces (the nodes' own path).
            assert sim is not None and axes is not None
            assert bin_data is not None and bin_indptr is not None
            assert particle_bin is not None and valid_mask is not None
            assert calculator is not None
            model = BinResultModel(
                sim=sim,
                source_sim=source_sim,
                axes=axes,
                bin_data=bin_data,
                bin_indptr=bin_indptr,
                particle_bin=particle_bin,
                valid_mask=valid_mask,
                calculator=calculator,
                scope_signature=scope_signature,
                parent=parent._model if parent is not None else None,
                owner=self,
            )
        else:
            # Spawn-layer model-ification: the executor builds the model first
            # and the façade wraps it (bind the owner back-reference here).
            model._owner = self

        # Every façade attribute comes off the model, so the two construction
        # paths above cannot drift apart when a field is added.
        self._model = model
        self.sim = model.sim
        self.source_sim = model.source_sim
        self._axes = model.axes
        self.shape_bins = model.shape_bins
        self.nbins = int(np.prod(self.shape_bins, dtype=int))
        self.ndim = model.ndim
        self._bin_data = model.bin_data
        self._bin_indptr = model.bin_indptr
        self._particle_bin = model.particle_bin
        self._valid_mask = model.valid_mask
        self._calculator = model.calculator
        self._scope_signature = model.scope_signature
        self._eager_context: ExecutionContext | None = None
        self._parent = model.parent.owner if model.parent is not None else None

        self._diagnostics = BinsResultEngine()
        self._query_service = BinQueryService(self._model, self, self._diagnostics, extensions=type(self)._extensions)
        self._subresults = BinSubresultStore(self)
        self._measure_resolver = BinMeasureResolver()
        self._geometry = BinGeometry(self._model, self._measure_resolver)

        # Subscribe to global measure-type redefinitions (e.g.
        # BinAxis.register_measure_type(..., overwrite=True)) so that
        # cached density entries are invalidated when a named type changes.
        from .registries import subscribe_measure_changes

        subscribe_measure_changes(self)

    @property
    def root(self) -> BinNDResult:
        return self if self._parent is None else self._parent.root

    @property
    def is_root(self) -> bool:
        return self._parent is None

    @property
    def model(self) -> BinResultModel:
        """The underlying :class:`BinResultModel` data container for this result."""
        return self._model

    @property
    def parent(self) -> BinNDResult | None:
        """The parent result this subresult was derived from, or ``None`` for a root."""
        return self._parent

    @property
    def total_nbins(self) -> int:
        """Alias for :attr:`nbins`."""
        return self.nbins

    @property
    def unassigned_count(self) -> int:
        return self._model.unassigned_count

    @property
    def count(self) -> BinsArray:
        return self._resolve_query("count")

    @property
    def particles_at_bin(self) -> BinParticlesAccessor:
        """Accessor for retrieving the particles in each bin.

        Examples
        --------
        >>> bins.particles_at_bin[0]  # particles in the first bin
        >>> bins.particles_at_bin[1:5]  # particles in bins 1 through 4
        >>> bins.particles_at_bin[1, 3, 5]  # particles in bins 1, 3, and 5
        >>> bins.particles_at_bin[:, 0]  # particles in the first bin along the second axis (for 2D or higher)

        """
        return BinParticlesAccessor(self)

    @property
    def axes(self) -> BinAxisAccessor:
        """The bin axes: an iterable, indexable accessor over each axis.

        Supports ``for ax in bins.axes``, ``len(bins.axes)``, ``bins.axes[0]``,
        ``bins.axes["r"]``, ``bins.axes.r``, ``bins.axes.find({...})`` and
        ``bins.axes.set_measure_type("r", "annulus")``.

        Examples
        --------
        >>> bins.axes.r.centers.tolist()
        [1.0, 3.0, 5.0]
        >>> bins.axes["r"] is bins.axes[0]
        True
        """
        return BinAxisAccessor(self._axes, owner=self)

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean mask marking particles that were successfully assigned to a bin."""
        mask = self._valid_mask
        if mask is None:  # pragma: no cover - both construction paths set it
            raise RuntimeError("this binned result has no particle assignment")
        return mask

    @property
    def cache(self) -> BinCacheView:
        """Cache / query diagnostics for this result."""
        return BinCacheView(self)

    @property
    def nsubs(self) -> int:
        return self._subresults.count()

    @property
    def edges(self) -> np.ndarray:
        return self._geometry.edges

    @property
    def mins(self) -> np.ndarray:
        return self._geometry.mins

    @property
    def maxs(self) -> np.ndarray:
        return self._geometry.maxs

    @property
    def centers(self) -> np.ndarray:
        return self._geometry.centers

    @property
    def widths(self) -> np.ndarray:
        return self._geometry.widths

    def _require_1d(self, name: str) -> None:
        self._geometry._require_1d(name)

    def _measured_groups(self):
        yield from self._measured_renders()
        for name, sub in self._subresults.measured_subsets():
            yield name, sub._query_service.materialized()
            for renderer, fields in sub._measured_renders():
                yield f"{name}/{renderer}", fields

    def _bin_payload(self) -> dict[str, Any]:
        return encode_bins(self.axes, self._query_service.materialized(), self._measured_groups())

    def families(self) -> Any:
        return self.sim.families()

    @property
    def stat(self) -> BinNDStatAccessor:
        """Accessor for pipeline statistic queries.

        Examples
        --------
        >>> bins.stat["mass.sum"]  # per-bin mass sum
        >>> bins.stat["vz.abs.mean"]  # per-bin mean of |vz|
        >>> bins.stat.keys()  # example keys for all registered statistics

        you can also specify a weight field for weighted statistics using the @ syntax:
        >>> bins.stat["age.median@mass"]  # per-bin mass-weighted median of age
        >>> bins.stat["age.p33@mass"]  # per-bin mass-weighted 33rd percentile of age
        >>> bins.stat["vz.abs.mean@mass"]  # per-bin mass-weighted mean of |vz|

        """
        return BinNDStatAccessor(self)

    def _ipython_key_completions_(self) -> list[str]:
        return self._query_service.keys()

    @property
    def queries(self) -> BinQueriesView:
        """Catalog of per-bin queries available on this result.

        Examples
        --------
        >>> bins.queries.names()  # all query keys, e.g. "mass.sum"
        >>> bins.queries.properties()  # registered derived-property keys
        >>> bins.queries.explicit("mass", "sum")
        """
        return BinQueriesView(self)

    def get_subresult(self, subset: Any) -> SubBinNDResult:
        return self._subresults.get(subset)

    @overload
    def __getitem__(self, key: str) -> BinsArray: ...
    @overload
    def __getitem__(self, key: FilterBase | Filter | Family) -> SubBinNDResult: ...
    @overload
    def __getitem__(self, key: CalculatorBase) -> BinsArray: ...
    def __getitem__(self, key: Any) -> SubBinNDResult | BinsArray:
        """Resolve a per-bin query or a sub-result selector.

        String keys compute per-bin quantities (pipeline statistics, derived
        properties, geometry, or density).  A bool mask, a
        :class:`~pynbodyext.calculate.nodes.filters.FilterBase` such as
        ``Sphere("30 kpc") & FamilyFilter("star")``, a pynbody :class:`Filter`, or
        a :class:`Family` returns a :class:`SubBinNDResult` over that subset — on
        *the same bins*, which is what ``bins[filter]`` means and why it is not
        the same as re-binning the filtered snapshot: ``mode="equaln"`` would
        recompute the edges from the subset.  Any other callable, and calculators,
        are evaluated per-bin via :meth:`apply`.

        Examples
        --------
        >>> bins["count"]  # per-bin particle counts -> BinsArray
        >>> bins["mass.sum"]  # per-bin mass -> BinsArray
        >>> bins["density"]  # per-bin mass density -> BinsArray
        >>> mask = sim["r"] > 3.0
        >>> sub = bins[mask]  # SubBinNDResult over a particle subset
        >>> sub = bins[Sphere("30 kpc") & FamilyFilter("star")]  # the same bins
        >>> bins["vr.mean@mass"]  # mass-weighted per-bin mean of vr
        """
        if isinstance(key, str):
            # Axis properties like "r.center" must be accessed via bins.axes["r"].center
            # String queries only handle: geometry/derived properties and pipeline stat queries
            return self._resolve_query(key)
        if isinstance(key, SELECTOR_TYPES):
            # Selectors first: our filters are calculators, and pynbody's filters
            # are callable, so the calculator branch below would *apply* one per
            # bin instead of selecting a sub-result from it.
            return self._subresults.from_key(key)
        if isinstance(key, CalculatorBase) or (callable(key) and not isinstance(key, bytes)):
            return self._apply(key)
        if isinstance(key, tuple) or isinstance(key, (int, np.integer, slice)) or is_int_sequence(key):
            raise TypeError("Bin selectors must use bins.particles_at_bin[...], not BinNDResult.__getitem__.")
        return self._subresults.from_key(key)

    def __getattr__(self, name: str) -> Any:
        if name in {"center", "width", "min", "max", "edges"} and self.ndim == 1:
            # Convenience shortcuts for 1D results – delegate to the axis object
            return getattr(
                self._axes[0],
                {"center": "centers", "width": "widths", "min": "mins", "max": "maxs", "edges": "edges"}[name],
            )
        try:
            sub = getattr(self.sim, name)
        except AttributeError as exc:
            raise AttributeError(name) from exc
        if _is_sim_like(sub):
            return self.get_subresult(sub)
        raise AttributeError(name)

    @property
    def gas(self) -> SubBinNDResult:
        """Sub-result over the ``gas`` family.

        Examples
        --------
        >>> gas = bins.gas
        >>> gas["count"].tolist()
        [2, 0, 0]
        """
        return self._family_subresult("gas")

    @property
    def g(self) -> SubBinNDResult:
        return self._family_subresult("gas")

    @property
    def dm(self) -> SubBinNDResult:
        return self._family_subresult("dm")

    @property
    def star(self) -> SubBinNDResult:
        return self._family_subresult("star")

    @property
    def s(self) -> SubBinNDResult:
        return self._family_subresult("star")

    def _family_subresult(self, family_name: str) -> SubBinNDResult:
        try:
            family = get_family(family_name)
        except Exception as exc:
            raise AttributeError(f"Family {family_name!r} not found.") from exc
        return self._subresults.from_key(family)

    def _resolve_query(self, key: str) -> BinsArray:
        # Shared-scope queries (axis/geometry) are computed once on the root and
        # reused by subresults; the service itself is model-pure.
        scope = type(self)._extensions.query_scope(self, key)
        if not self.is_root and scope in self._SHARED_SCOPES:
            return self.root._resolve_query(key)
        return self._query_service.resolve(key)

    def multi_index_array(self) -> np.ndarray:
        return self._geometry.multi_index_array()

    def _stat_pipeline(
        self,
        field: str,
        transforms: list[str],
        terminal_stat: Any,
        *,
        weight: str | Callable[[Any], Any] | Any | None = None,
        query_key: str | None = None,
    ) -> BinsArray:
        return self._query_service.stat_pipeline(field, transforms, terminal_stat, weight=weight, query_key=query_key)

    def _stat_explicit(
        self,
        field: str,
        statistic: str,
        weight: str | Callable[[Any], Any] | Any | None = None,
        transforms: list[str] | None = None,
    ) -> BinsArray:
        """Explicitly compute a per-bin statistic.

        Equivalent to ``bins["field.stat"]`` but accepts optional transforms and
        weight.

        Parameters
        ----------
        field : str
            Simulation field name.
        statistic : str
            Statistic name (``"sum"``, ``"mean"``, ``"median"``, ``"p16"``, ...).
        weight : str or callable, optional
            Optional per-particle weight field / callable.
        transforms : list[str], optional
            Optional element-wise transforms (``"abs"``, ``"log"``, ...).

        Returns
        -------
        BinsArray
            The per-bin statistic.

        Examples
        --------
        >>> bins.queries.explicit("mass", "sum")
        >>> bins.queries.explicit("vz", "mean", transforms=["abs"])
        >>> bins.queries.explicit("mass", "mean", weight="mass")
        """
        return self._query_service.stat_explicit(field, statistic, weight=weight, transforms=transforms)

    def _apply(
        self,
        query: Callable[[Any], Any] | CalculatorBase[Any, Any],
        *,
        name: str | None = None,
        empty: float = np.nan,
        vectorized: bool = False,
    ) -> BinsArray:
        """Evaluate *query* on each bin's particle subset and return a :class:`BinsArray`.

        Parameters
        ----------
        query:
            A callable ``(SimSnap) -> scalar`` or a :class:`CalculatorBase`.  The
            callable receives the particle sub-snapshot for each bin and must return
            a scalar value.
        name:
            Optional name for the resulting array.
        empty:
            Fill value for empty bins (default ``nan``).
        vectorized:
            If ``True``, *query* is expected to accept the full simulation snap and
            a flat ``particle_bin`` index array (shape ``(n_particles,)``, ``-1`` for
            unassigned particles) and must return a 1-D array of length ``nbins``.  This
            path bypasses the per-bin loop entirely and is much faster for large grids.

            Signature: ``query(sim, particle_bin) -> np.ndarray``

        Returns
        -------
        BinsArray
            The per-bin result, one row/entry per bin.

        Examples
        --------
        >>> bins.queries.apply(lambda sub: sub["vz"].mean())  # per-bin mean of vz
        >>> bins.queries.apply(
        ...     lambda sim, pb: np.bincount(pb, minlength=bins.nbins), vectorized=True
        ... )  # fast vectorized count
        """
        return self._query_service.apply(query, name=name, empty=empty, vectorized=vectorized)

    def _callable_cache_token(self, query: Any) -> Any:
        return self._query_service.callable_cache_token(query)

    # ------------------------------------------------------------------
    # Axis measure type configuration
    # ------------------------------------------------------------------

    def _set_axis_measure_type(self, alias: str, type_name: str | None) -> None:
        """Assign a registered measure type to an axis *alias* — **per-instance**.

        Only affects this :class:`BinNDResult` and its subresults.  Other
        instances are **not** affected.  Cached density entries that depend
        on the axis measure are invalidated for this instance only.

        Pass ``type_name=None`` to remove a previously set per-instance
        override, reverting to the global behaviour for *alias*.

        For a **global** change use :meth:`BinAxis.register_measure_type`
        with ``overwrite=True``.

        Parameters
        ----------
        alias:
            The axis alias (or prop name) to assign the measure type to.
        type_name:
            A measure type name previously registered via
            :meth:`BinAxis.register_measure_type`.  Built-in types include
            ``"spherical_shell"``, ``"annulus"``, and ``"linear"``.
            Pass ``None`` to clear a previously set override.

        Examples
        --------
        >>> bins.axes.set_measure_type("r", "linear")  # bin widths instead of shell volume
        >>> bins.axes.set_measure_type("r", None)  # revert to the default measure
        >>> bins["measure"].shape_bins
        (3,)
        """
        from .registries import AXIS_MEASURE_TYPES as _types

        if type_name is None:
            if self._measure_resolver.get(alias) is None:
                return
            self._measure_resolver.set(alias, None)
        else:
            if type_name not in _types:
                raise KeyError(f"Unknown measure type {type_name!r}. Known types: {sorted(_types)}.")
            old_type = self._measure_resolver.get(alias)
            if old_type == type_name:
                return  # no change — nothing to do
            self._measure_resolver.set(alias, type_name)

        n, names = self._invalidate_measure_dependent_caches()

        if n > 0:
            unique = sorted(set(names))
            entr = "y" if n == 1 else "ies"
            self._calculator.warning(
                f"Per-instance measure type for axis {alias!r} changed to "
                f"{type_name!r}. Cleared {n} cached entr{entr}: "
                f"{', '.join(unique)}."
            )

    def _invalidate_measure_dependent_caches(self) -> tuple[int, list[str]]:
        """Drop the cached entries that depend on an axis measure, in this result
        and in every sub-result below it.

        The measure of an axis names what a bin's weight is (a shell volume, an
        annulus, the bin width), so a cached density computed under one measure is
        wrong under another.  Called when the global measure-type table is
        redefined and when a per-instance override changes; the two used to walk
        the sub-results separately.
        """
        count, names = self._query_service.invalidate_measure_dependent_cache()
        for sub in self._subresults.values():
            sub_count, sub_names = sub._query_service.invalidate_measure_dependent_cache()
            count += sub_count
            names.extend(sub_names)
        return count, names

    def _on_axis_measure_change(self, alias: str, type_name: str) -> tuple[int, list[str]]:
        """Called by the global subscriber mechanism when a measure type is redefined.

        Invalidates measure-dependent cache entries on this instance and all
        subresults.  Returns ``(count, cleared_names)``.
        """
        return self._invalidate_measure_dependent_caches()

    @classmethod
    def register_transform(
        cls, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
    ) -> None:
        cls._extensions.register_transform(name, func, overwrite=overwrite)

    @overload
    @classmethod
    def register_derived(
        cls,
        fn: BinDerivedFunc,
        *,
        name: None = None,
        scope: str = "derived",
        condition: BinDerivedCondition | None = None,
        allow_sph: bool = False,
        overwrite: bool = False,
    ) -> BinDerivedFunc: ...
    @overload
    @classmethod
    def register_derived(
        cls,
        fn: str,
        *,
        name: None = None,
        scope: str = "derived",
        condition: BinDerivedCondition | None = None,
        allow_sph: bool = False,
        overwrite: bool = False,
    ) -> Callable[[BinDerivedFunc], BinDerivedFunc]: ...
    @overload
    @classmethod
    def register_derived(
        cls,
        fn: None = None,
        *,
        name: str | None = None,
        scope: str = "derived",
        condition: BinDerivedCondition | None = None,
        allow_sph: bool = False,
        overwrite: bool = False,
    ) -> Callable[[BinDerivedFunc], BinDerivedFunc]: ...
    @classmethod
    def register_derived(
        cls,
        fn: BinDerivedFunc | str | None = None,
        *,
        name: str | None = None,
        scope: str = "derived",
        condition: BinDerivedCondition | None = None,
        allow_sph: bool = False,
        overwrite: bool = False,
    ) -> Any:
        """Register a derived per-bin property.

        The decorated function receives the :class:`BinNDResult` (or its data
        model) and returns a per-bin array/``BinsArray`` whose leading dimensions
        match the bin grid.  A ``condition`` can gate availability per result
        (e.g. ``has_axis({"x"})``).

        Parameters
        ----------
        fn : callable or str, optional
            The function (or its name when used as a factory).
        name : str, optional
            Registration name (defaults to ``fn.__name__``).
        scope : {"derived", "geometry", "particles"}, default: "derived"
            Query scope; ``geometry``/``axis`` results are shared with sub-results.
        condition : callable, optional
            ``lambda result -> bool`` gating availability.
        allow_sph : bool, default: False
            Whether :attr:`sph_render` may answer this property too.  Set it when
            the callback is a *per-cell* function of the quantities it reads — the
            same callback then runs against smoothed queries, so e.g. a ratio of
            two ``mass.sum`` maps becomes the ratio of two SPH maps.  Leave it
            off for anything order-dependent across cells (a cumulative sum) or
            defined on the strict particle census, where smoothing would change
            what the number means.
        overwrite : bool, default: False
            Whether to replace an existing property with the same name.

        Examples
        --------
        >>> import numpy as np
        >>> @Bin1D.derived("x_span", condition=has_axis({"x"}), overwrite=True)
        ... def x_span(result):
        ...     axis = result.find_axis({"x"})
        ...     return np.full(result.nbins, float(axis.maxs[-1] - axis.mins[0]))
        >>> "x_span" in Bin1D("x", vmin=0, vmax=6, nbins=3)(sim).keys()
        True

        A property that is a pointwise function of smoothed queries can be
        rendered too::

        >>> @BinNDResult.derived("mass_ratio", allow_sph=True, overwrite=True)
        ... def mass_ratio(result):
        ...     return result.gas["mass.sum"] / result["mass.sum"]
        >>> bins.sph_render["mass_ratio"]  # doctest: +SKIP
        """
        return cls._extensions.register_derived(
            cls, fn, name=name, scope=scope, condition=condition, allow_sph=allow_sph, overwrite=overwrite
        )

    derived = register_derived
    derived_property = register_derived

    def __repr__(self) -> str:
        parent_flag = "root" if self.is_root else "sub"
        aliases = ",".join(axis.alias for axis in self._axes)
        return f"<{type(self).__name__} type={parent_flag} ndim={self.ndim} shape={self.shape_bins} axes={aliases} nsubs={self.nsubs} ncache={self.cache.total_cached}>"


class SubBinNDResult(BinNDResult):
    """A selection of particles on its root's grid."""


def _has_family(name: str) -> Callable[[Any], bool]:
    def condition(bins: Any) -> bool:
        try:
            return any(getattr(family, "name", str(family)) == name for family in bins.families())
        except Exception:
            return False

    return condition


@BinNDResult.derived("measure", scope="geometry")
def _bin_measure(bins: BinResultModel) -> np.ndarray:
    """Per-bin physical measure — product of each axis's effective measure.

    Respects any per-instance overrides set via
    :meth:`BinAxisAccessor.set_measure_type`.

    For a 1-D radial grid this is the shell volume; for a 1-D projected grid
    the annulus area; for a generic ND grid the product of per-axis measures.
    """
    return bins.measure


@BinNDResult.derived("count", scope="particles")
def _count(bins: BinNDResult) -> np.ndarray:
    valid_mask = bins.valid_mask
    if not valid_mask.any():
        return np.zeros(bins.nbins, dtype=int)
    return np.bincount(bins.particle_bin[valid_mask], minlength=bins.nbins).astype(int)


@BinNDResult.derived(
    "vcirc", condition=lambda bins: bins.ndim == 1 and any(axis_matches(axis, {"r", "rxy"}) for axis in bins.axes)
)
def _vcirc(bins: BinNDResult) -> np.ndarray:
    """Per-bin circular velocity from the gravitational field.

    Available on 1-D radial (``r`` / ``rxy``) profiles only.  For each bin
    radius ``R`` the magnitude of the gravitational acceleration is evaluated
    at a set of points on the mid-plane circle of radius ``R`` (averaging a few
    azimuthal samples so a lumpy distribution does not bias one azimuth), then
    ``sqrt(<|a|> * R)`` is returned.

    The acceleration is computed by the gravity backend (``tree`` by default)
    from ``sim['pos']``, ``sim['mass']`` and ``sim['smooth']`` — i.e. the
    particles of :attr:`~BinNDResult.sim`.  For a spherically symmetric mass
    distribution this equals ``sqrt(G * M_enc(<R) / R)``, the classic
    circular (rotation) velocity.

    Returns a :class:`pynbody.array.SimArray` in ``km s**-1``.

    Raises
    ------
    ImportError
        If the compiled ``pynbodyext._native`` extension (the gravity backend)
        is not available.  ``vcirc`` stays listed on radial profiles so it can
        be discovered; calling it without the extension names what is missing.
    """
    from pynbody.array import SimArray

    from pynbodyext.util import deps

    # Read the flag at call time (not import time) so tests can monkeypatch it.
    if not deps.GRAVITY_NATIVE_AVAILABLE:
        raise ImportError(
            "bins['vcirc'] needs the compiled pynbodyext._native extension (the gravity backend). "
            + deps.native_unavailable_reason(),
            name=deps.NATIVE_MODULE,
        ) from deps.native_import_error()

    from pynbodyext.gravity import KernelKind, calculate_acceleration

    sim = bins.sim
    centers = bins.centers

    # Bin-center radii as a unit-bearing array (kpc for a physical r/rxy
    # profile).  Keep the axis units if present so the kpc→km conversion is
    # exact; otherwise fall back to the snapshot's position units.
    if isinstance(centers, SimArray):
        radii_arr = centers
        radii = np.asarray(centers)
    else:
        radii = np.asarray(centers)
        radii_arr = SimArray(radii, units=sim["pos"].units)

    # Sample the mid-plane circle at each bin radius.
    n_azimuth = 8
    angles = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    rr = np.repeat(radii, n_azimuth)
    aa = np.tile(angles, radii.size)
    points = np.zeros((rr.size, 3), dtype=float)
    points[:, 0] = rr * np.cos(aa)
    points[:, 1] = rr * np.sin(aa)

    softening = get_array(sim, "smooth")
    # A softening kernel must accompany any softening length (KernelKind.No is
    # only valid with no softenings).  Plummer with eps=0 reduces to Newtonian,
    # so it is exact whenever sim['smooth'] is present.
    kernel = KernelKind.Plummer if softening is not None else KernelKind.No
    acc = calculate_acceleration(sim, positions=points, softening=softening, method="tree", kernel=kernel, theta=0.7)
    # |a| in km s**-2, averaged over the azimuthal samples at each radius.
    acc_mag = np.linalg.norm(np.asarray(acc), axis=1)
    mean_a = acc_mag.reshape(radii.size, n_azimuth).mean(axis=1)

    # vcirc = sqrt(|a| * R): a is km/s**2, so R must be in km for the product
    # to yield km**2/s**2 (and sqrt → km/s).
    R_km = np.asarray(radii_arr.in_units("km"))
    with np.errstate(divide="ignore", invalid="ignore"):
        vcirc = np.sqrt(mean_a * R_km)

    out = SimArray(vcirc, units="km s**-1")
    out.sim = sim
    return out


@BinNDResult.derived("density", overwrite=True)
def _density(bins: BinNDResult) -> np.ndarray:
    """Per-bin mass density: total mass divided by physical measure.

    Equivalent to ``bins["mass.sum.density"]`` and ``bins["mass.density"]``
    — all three share the same cache entry under the canonical key
    ``"mass.sum.density"``.

    For a 1-D radial profile this is the volumetric mass density
    (mass / shell_volume).  For a 1-D projected profile this is the
    surface mass density (mass / annulus_area).
    """
    return bins["mass.sum.density"]


@BinNDResult.derived("number_density", overwrite=False, allow_sph=True)
def _number_density(bins: BinNDResult) -> np.ndarray:
    """Per-bin number density: particle count divided by physical measure.

    A pointwise ratio of two per-cell quantities, so the smoothed version is the
    kernel-integrated count over the same cell measure.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return bins["count"] / bins["measure"]


@BinNDResult.derived("enclosed_mass")
def _enclosed_mass(bins: BinNDResult) -> np.ndarray:
    """Accumulate a profile's mass, preserving invalid masses in occupied shells."""
    mass = bins["mass.sum"]
    if bins.ndim == 1:
        mass = mass.copy()
        mass[bins["count"] == 0] = 0.0
    return mass.cumsum()


@BinNDResult.derived("gas_fraction", condition=_has_family("gas"), allow_sph=True)
def gas_fraction(bins: BinNDResult) -> np.ndarray:
    """Per-bin gas mass fraction, available through :attr:`sph_render` too.

    Each family's mass is summed in its own cell, so the smoothed version is the
    ratio of the two *kernel-integrated* masses — a gas fraction that a cell
    borrows from its neighbours, like every other sph_render query.
    """
    gas_mass_sum = bins.gas["mass.sum"]
    total_mass_sum = bins["mass.sum"]
    numerator: np.ndarray = np.nan_to_num(np.asarray(gas_mass_sum).ravel(), nan=0.0)
    denominator: np.ndarray = np.asarray(total_mass_sum).ravel()
    values = np.full(bins.nbins, np.nan, dtype=float)
    valid = np.isfinite(denominator) & (denominator != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        values[valid] = numerator[valid] / denominator[valid]
    return values
