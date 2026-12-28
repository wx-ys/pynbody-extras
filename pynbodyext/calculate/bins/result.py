"""Binned-result objects and derived properties.

This module defines :class:`BinNDResult` (and its sub-result :class:`SubBinNDResult`),
the object returned by :class:`~.nodes.Bin1D`/:class:`~.nodes.BinND`.  It exposes
string queries (``bins["mass.sum"]``), pipeline-statistics access (``bins.stat``),
per-bin :meth:`~BinQueriesView.apply`, geometry helpers (``centers``/``measure``/``axis``),
family sub-results (``gas``/``dm``/``star``), and the derived-property registry
(``BinNDResult.derived``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast, overload

import numpy as np
from pynbody.family import get_family
from pynbody.snapshot import SimSnap

import pynbodyext.calculate.bins as _bins  # noqa: TC001 - resolve SavedBins in runtime annotations
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.store.codec import BinValue
from pynbodyext.util._type import register_annotation_names

from ._adapters.fields import grid_profiles_type
from ._adapters.sph import BinSphRenderMixin
from .accessors import BinParticlesAccessor
from .arrays import BinsArray, Field1D, Field2D, Field3D, _FieldT
from .axes import BinAxis, BinAxisAccessor, BinDerivedCondition, BinDerivedFunc, BinMeasureResolver
from .columns import ColumnKey, PerBin, live_column
from .extensions import BIN_RESULT_EXTENSIONS, BinExtensionRegistry, BinQuery, describe
from .geometry import BinGeometry
from .grid_operations import GridOperations
from .model import BinResultModel
from .plot import BinPlotMixin
from .query import BinQueryService
from .registries import BinsRegistry
from .science import ScienceQueries
from .selectors import is_int_sequence
from .statistics import BinNDStatAccessor
from .subresults import SELECTOR_TYPES, BinSubresultStore

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.family import Family
    from pynbody.filt import Filter

    from pynbodyext.calculate.nodes.filters import FilterBase
    from pynbodyext.calculate.runtime.context import ExecutionContext

    from .profiles import GridProfiles
else:
    from typing import ForwardRef

    GridProfiles = ForwardRef("grid_profiles_type()")


_Column = TypeVar("_Column")


class BinsResultEngine:
    """Collect chronological query diagnostics for a binned result.

    Each record appends an event name with its payload. Inspect the result's
    cache view for the number of cached columns and subresults.

    Attributes
    ----------
    diagnostics : list of dict
        Mutable event records in emission order.

    See Also
    --------
    BinNDResult : Access the cache view on a live result.

    Examples
    --------
    Read diagnostics after querying a measured column.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2.0, 4.0, 6.0]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> grid = x(sim)
    >>> mass = grid["mass.sum"]
    >>> assert grid.cache.queries() and grid.cache.num_cached >= 1
    """

    def __init__(self) -> None:
        self.diagnostics: list[dict[str, Any]] = []

    def record(self, event: str, **payload: Any) -> None:
        """Append a named query event and its details to the diagnostics list."""
        self.diagnostics.append({"event": event, **payload})


@dataclass(slots=True)
class BinCacheView:
    """Cache / query diagnostics for a binned result.

    Available as ``result.cache`` so the four diagnostic entry points live in
    one place instead of on the main facade.
    """

    _owner: Any

    def report(self) -> dict[str, Any]:
        """Report local and total query counts and the number of subresults."""
        return self._owner._query_service.cache_report()

    def queries(self) -> list[dict[str, Any]]:
        """Recorded events with query keys and scopes where available."""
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
class BinQueriesView(ScienceQueries, Generic[_FieldT]):
    """Catalog and explicit evaluation of the per-bin queries a result offers.

    Available as ``result.queries``; groups the former flat ``keys()`` /
    ``property_keys()`` / ``stat_explicit()`` / ``apply()`` surface.
    """

    _owner: BinNDResult[_FieldT]

    def describe(self, key: str | BinQuery[Any]) -> dict[str, Any]:
        """Inspect a field definition without running the measurement."""
        return describe(key, self._owner)

    def group(self, key: Any, compute: Callable[[], _Column]) -> _Column:
        """Share a successful multi-output kernel locally, outside the saved fields."""
        return self._owner._query_service.group(key, compute)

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
        *,
        method: str | None = None,
    ) -> _FieldT:
        """Compute a per-bin statistic explicitly (equivalent to ``bins["field.stat"]``)."""
        return self._owner.stat(field, statistic, weight=weight, transforms=transforms, method=method)

    def apply(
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
            callable receives the particle sub-snapshot for each nonempty bin
            and returns a scalar or an array of the same shape for each bin.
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
            The per-bin result. Compatible units convert to the first reported
            unit. Masked components become NaN. With vectorized=True the
            callable supplies its own empty-bin values.

        Examples
        --------
        >>> bins.queries.apply(lambda sub: sub["vz"].mean())  # per-bin mean of vz
        >>> bins.queries.apply(
        ...     lambda sim, pb: np.bincount(pb[pb >= 0], minlength=bins.nbins), vectorized=True
        ... )  # fast vectorized count
        """
        return self._owner._query_service.apply(query, name=name, empty=empty, vectorized=vectorized)


class BinNDResult(BinPlotMixin, BinSphRenderMixin, BinValue, GridOperations[_FieldT]):
    """A live grid with particle membership and on-demand bin measurements.

    Attributes
    ----------
    axes : BinAxisAccessor
        Materialized geometry in bin order.
    shape_bins : tuple of int
        One interval count for each axis.
    ndim : int
        Number of axes.
    sim : SimSnap
        Live particle view used by subsequent queries.
    particles_at_bin : BinParticlesAccessor
        Select particles by grid cell, flat index or Boolean bin mask.
    stat : BinNDStatAccessor
        Explicit weight and transform interface for per-bin reductions.

    See Also
    --------
    SavedBins : Read previously materialized fields without the source snapshot.

    Notes
    -----
    Obtain this value by calling a Bin1D or BinND plan, or through
    .run(sim).value. A query computes and caches fields against the current
    particle view. For example, density divides mass by the configured physical
    measure. A family or particle mask keeps the original grid edges.

    Use select to detach columns before releasing the snapshot. A transaction that
    saves an unevaluated result does not implicitly compute every possible column.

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
    queries from :class:`~._adapters.sph.BinSphRenderMixin`; both are adapters that
    defer their heavy imports to the call, so importing this module stays free of
    matplotlib (``tests/test_bins_import_weight.py``).

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinNDResult, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> assert isinstance(grid, BinNDResult)
    >>> np.testing.assert_allclose(grid.centers, [0.5, 1.5])
    >>> np.testing.assert_array_equal(grid["count"], [2, 1])
    >>> np.testing.assert_allclose(grid["mass.sum"], [4, 5])
    >>> sub = grid[sim["mass"] > 2.0]
    >>> np.testing.assert_array_equal(sub["count"], [1, 1])
    >>> assert grid["density"].shape_bins == (2,)
    """

    _extensions: ClassVar[BinExtensionRegistry] = BIN_RESULT_EXTENSIONS
    _model: BinResultModel
    _query_service: BinQueryService
    _local_geometry: BinGeometry | None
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
        calculator: CalculatorBase[Any, BinNDResult] | None = None,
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

        # Keep the public attributes. Internal assignment and geometry live on the model.
        self._model = model
        self.sim = model.sim
        self.source_sim = model.source_sim
        self.shape_bins = model.shape_bins
        self.nbins = model.nbins
        self.ndim = model.ndim
        self._eager_context: ExecutionContext | None = None

        self._diagnostics = BinsResultEngine()
        self._query_service = BinQueryService(self._model, self, self._diagnostics, extensions=type(self)._extensions)
        self._subresults = BinSubresultStore(self)
        self._measure_resolver = BinMeasureResolver(None if self.is_root else self._subresults._inherited_measure)
        self._local_geometry = None

        # Subscribe to global measure-type redefinitions (e.g.
        # BinAxis.register_measure_type(..., overwrite=True)) so that
        # cached density entries are invalidated when a named type changes.
        from .registries import subscribe_measure_changes

        subscribe_measure_changes(self)

    @property
    def _geometry_owner(self) -> BinNDResult:
        if self.is_root or self._measure_resolver._has_overrides:
            return self
        return self._subresults._measure_parent()._geometry_owner

    @property
    def _geometry(self) -> BinGeometry:
        owner = self._geometry_owner
        if owner._local_geometry is None:
            owner._local_geometry = BinGeometry(owner._model, owner._measure_resolver)
        return owner._local_geometry

    @property
    def root(self) -> BinNDResult:
        """Follow the parent chain to the original grid, returning this grid if already at the root."""
        parent = self.parent
        return self if parent is None else parent.root

    @property
    def is_root(self) -> bool:
        """Report whether this result has no parent grid."""
        return self.parent is None

    @property
    def model(self) -> BinResultModel:
        """The underlying :class:`BinResultModel` data container for this result."""
        return self._model

    @property
    def parent(self) -> BinNDResult | None:
        """The parent result this subresult was derived from, or ``None`` for a root."""
        return self._model.parent.owner if self._model.parent is not None else None

    @property
    def total_nbins(self) -> int:
        """Alias for :attr:`nbins`."""
        return self.nbins

    @property
    def unassigned_count(self) -> int:
        """Count particles in the active sample that were assigned to no bin."""
        return self._model.unassigned_count

    @property
    def count(self) -> BinsArray:
        """Resolve the number of selected particles assigned to each bin."""
        return self._query_service.resolve("count")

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
        return BinAxisAccessor(self._model.axes, owner=self)

    @property
    def valid_mask(self) -> np.ndarray:
        """Boolean mask marking particles that were successfully assigned to a bin."""
        mask = self._model.valid_mask
        if mask is None:  # pragma: no cover - both construction paths set it
            raise RuntimeError("this binned result has no particle assignment")
        return mask

    @property
    def cache(self) -> BinCacheView:
        """Cache / query diagnostics for this result."""
        return BinCacheView(self)

    @property
    def nsubs(self) -> int:
        """Count cached subset results across the root grid and its selection paths."""
        return self._subresults.count()

    @property
    def edges(self) -> np.ndarray:
        """Return the edges or paired bounds of this one-dimensional grid."""
        return self._geometry.edges

    @property
    def mins(self) -> np.ndarray:
        """Return the lower boundary of each bin for this one-dimensional result."""
        return self._geometry.mins

    @property
    def maxs(self) -> np.ndarray:
        """Return the upper boundary of each bin for this one-dimensional result."""
        return self._geometry.maxs

    @property
    def centers(self) -> np.ndarray:
        """Return bin centres for this one-dimensional result."""
        return self._geometry.centers

    @property
    def widths(self) -> np.ndarray:
        """Return bin widths for this one-dimensional result."""
        return self._geometry.widths

    def _measured_groups(self):
        yield from self._measured_renders()
        for name, sub in self._subresults.measured_subsets():
            yield name, sub._query_service.materialized()
            for renderer, fields in sub._measured_renders():
                yield f"{name}/{renderer}", fields

    def _bin_payload(self) -> dict[str, Any]:
        from .archive import encode_bins

        return encode_bins(
            self.axes, self._query_service.materialized(), self._measured_groups(), self.sim.conversion_context()
        )

    @property
    def profile(self: BinNDResult[Field1D]) -> GridProfiles:
        """Access single-axis profile measurements on this live grid."""
        return grid_profiles_type()(self)

    def select(self, *keys: ColumnKey, **named: ColumnKey) -> _bins.SavedBins[_FieldT]:
        """Detach a selection of measured columns on one shared grid."""
        from .archive import detach_columns

        return detach_columns(self, keys, named)

    def as_1d(self) -> BinNDResult[Field1D]:
        """Verify that this grid has one axis and return it with one-dimensional field typing."""
        if self.ndim != 1:
            raise ValueError("Expected a 1-D grid")
        return cast("BinNDResult[Field1D]", self)

    def as_2d(self) -> BinNDResult[Field2D]:
        """Verify that this grid has two axes and return it with two-dimensional field typing."""
        if self.ndim != 2:
            raise ValueError("Expected a 2-D grid")
        return cast("BinNDResult[Field2D]", self)

    def as_3d(self) -> BinNDResult[Field3D]:
        """Verify that this grid has three axes and return it with three-dimensional field typing."""
        if self.ndim != 3:
            raise ValueError("Expected a 3-D grid")
        return cast("BinNDResult[Field3D]", self)

    def families(self) -> Any:
        """List particle families present in the grid's active simulation."""
        return self.sim.families()

    @property
    def stat(self) -> BinNDStatAccessor[_FieldT]:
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
    def queries(self) -> BinQueriesView[_FieldT]:
        """Catalog of per-bin queries available on this result.

        Examples
        --------
        >>> bins.queries.names()  # all query keys, e.g. "mass.sum"
        >>> bins.queries.properties()  # registered derived-property keys
        >>> bins.queries.explicit("mass", "sum")
        """
        return BinQueriesView(self)

    def get_subresult(self, subset: Any) -> SubBinNDResult:
        """Reuse or construct a binned result for a particle subset on this selection path."""
        return self._subresults.get(subset)

    @overload
    def __getitem__(self, key: str | BinQuery[Any] | PerBin) -> _FieldT: ...
    @overload
    def __getitem__(self, key: FilterBase | Filter | Family) -> SubBinNDResult[_FieldT]: ...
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
        are evaluated per-bin via :meth:`BinQueriesView.apply`.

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
        if isinstance(key, PerBin):
            return live_column(self, key)
        if getattr(key, "__bin_factory__", None):
            raise TypeError(f"Call {key.__bin_factory__}() to construct a bin query.")
        if isinstance(key, (str, BinQuery)):
            # Axis properties like "r.center" must be accessed via bins.axes["r"].center
            # String queries only handle: geometry/derived properties and pipeline stat queries
            return self._query_service.resolve(key)
        if isinstance(key, SELECTOR_TYPES):
            # Selectors first: our filters are calculators, and pynbody's filters
            # are callable, so the calculator branch below would *apply* one per
            # bin instead of selecting a sub-result from it.
            return self._subresults.from_key(key)
        if isinstance(key, CalculatorBase) or (callable(key) and not isinstance(key, bytes)):
            return self._query_service.apply(key)
        if isinstance(key, tuple) or isinstance(key, (int, np.integer, slice)) or is_int_sequence(key):
            raise TypeError("Bin selectors must use bins.particles_at_bin[...], not BinNDResult.__getitem__.")
        return self._subresults.from_key(key)

    def __getattr__(self, name: str) -> Any:
        if name in {"center", "width", "min", "max", "edges"} and self.ndim == 1:
            # Convenience shortcuts for 1D results – delegate to the axis object
            return getattr(
                self._model.axes[0],
                {"center": "centers", "width": "widths", "min": "mins", "max": "maxs", "edges": "edges"}[name],
            )
        try:
            sub = getattr(self.sim, name)
        except AttributeError as exc:
            raise AttributeError(name) from exc
        if isinstance(sub, SimSnap):
            return self.get_subresult(sub)
        raise AttributeError(name)

    @property
    def gas(self) -> SubBinNDResult[_FieldT]:
        """Sub-result over the ``gas`` family.

        Examples
        --------
        >>> gas = bins.gas
        >>> gas["count"].tolist()
        [2, 0, 0]
        """
        return self._family_subresult("gas")

    @property
    def g(self) -> SubBinNDResult[_FieldT]:
        """Select the gas family on the current bin geometry."""
        return self._family_subresult("gas")

    @property
    def dm(self) -> SubBinNDResult[_FieldT]:
        """Select the dark matter family on the current bin geometry."""
        return self._family_subresult("dm")

    @property
    def star(self) -> SubBinNDResult[_FieldT]:
        """Select the stellar family on the current bin geometry."""
        return self._family_subresult("star")

    @property
    def s(self) -> SubBinNDResult[_FieldT]:
        """Select the stellar family using the short alias for the star subgrid."""
        return self._family_subresult("star")

    def _family_subresult(self, family_name: str) -> SubBinNDResult:
        try:
            family = get_family(family_name)
        except Exception as exc:
            raise AttributeError(f"Family {family_name!r} not found.") from exc
        return self._subresults.from_key(family)

    def query(self, *keys: str, method: str | None = None) -> dict[str, _FieldT]:
        """Compute named particle statistics, sharing support, moments and sorted values.

        The returned mapping retains the requested keys. A percentile method
        override is materialized in the saved column name (e.g. v.icdf50@mass).
        """
        return cast("dict[str, _FieldT]", self._query_service.resolve_many(keys, method=method))

    def multi_index_array(self) -> np.ndarray:
        """Return the C-order table of axis indices for every flat bin number."""
        return self._geometry.multi_index_array()

    # ------------------------------------------------------------------
    # Axis measure type configuration
    # ------------------------------------------------------------------

    def _set_axis_measure_type(self, alias: str, type_name: str | None) -> None:
        """Assign a registered measure type to an axis *alias* — **per-instance**.

        Subsets inherit the nearest override for each axis. Changing this
        selection invalidates its dependent columns and those of its
        descendants, leaving siblings and parents untouched.

        Pass ``type_name=None`` to remove a previously set per-instance
        override and restore inheritance for *alias*.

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
            self._model.calculator.warning(
                f"Per-instance measure type for axis {alias!r} changed to "
                f"{type_name!r}. Cleared {n} cached entr{entr}: "
                f"{', '.join(unique)}."
            )

    def _invalidate_measure_dependent_caches(self) -> tuple[int, list[str]]:
        """Drop the cached entries that depend on an axis measure, in this result
        and in every sub-result below it.

        The measure of an axis names what a bin's weight is (a shell volume, an
        annulus, the bin width), so a cached density computed under one measure is
        wrong under another. This walk handles a per-instance override.
        Global changes notify each live result directly.
        """
        count, names = self._invalidate_local_measure()
        for sub in self._subresults._descendants():
            sub_count, sub_names = sub._invalidate_local_measure()
            count += sub_count
            names.extend(sub_names)
        return count, names

    def _invalidate_local_measure(self) -> tuple[int, list[str]]:
        self._invalidate_sph()
        return self._query_service.invalidate_measure_dependent_cache()

    def _invalidate_extension_caches(self) -> None:
        self._query_service.clear()
        self._invalidate_sph()

    def _on_axis_measure_change(self, alias: str, type_name: str) -> tuple[int, list[str]]:
        """Called by the global subscriber mechanism when a measure type is redefined.

        Every live result is already subscribed individually.
        """
        return self._invalidate_local_measure()

    @classmethod
    def register_transform(
        cls, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
    ) -> None:
        """Register an array transform for use before a terminal bin statistic."""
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
        >>> "x_span" in Bin1D("x", vmin=0, vmax=6, nbins=3)(sim).queries.names()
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

    def __repr__(self) -> str:
        parent_flag = "root" if self.is_root else "sub"
        aliases = ",".join(axis.alias for axis in self._model.axes)
        return f"<{type(self).__name__} type={parent_flag} ndim={self.ndim} shape={self.shape_bins} axes={aliases} nsubs={self.nsubs} ncache={self.cache.total_cached}>"


BinsRegistry.result_type = BinNDResult

Bin1DResult = BinNDResult[Field1D]
Bin2DResult = BinNDResult[Field2D]
Bin3DResult = BinNDResult[Field3D]


class SubBinNDResult(BinNDResult[_FieldT]):
    """A live particle subset on the original bin grid.

    Attributes
    ----------
    axes : BinAxisAccessor
        Materialized geometry in bin order.
    shape_bins : tuple of int
        One interval count for each axis.
    ndim : int
        Number of axes.
    sim : SimSnap
        Live particle view used by subsequent queries.
    particles_at_bin : BinParticlesAccessor
        Select particles by grid cell, flat index or Boolean bin mask.
    stat : BinNDStatAccessor
        Explicit weight and transform interface for per-bin reductions.

    See Also
    --------
    BinNDResult : Compute membership for the parent grid.

    Notes
    -----
    Select a family or use a Boolean mask over particles on a live result.
    Membership changes while the axes stay fixed. Rebuilding an equal-count axis
    on the subset could produce different boundaries. Empty bins retain zero
    counts.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import SubBinNDResult, Bin1D
    >>> x = Bin1D("x", edges=[0, 1, 2])
    >>> grid = x(sim)
    >>> sub = grid[sim["mass"] > 2]
    >>> assert isinstance(sub, SubBinNDResult)
    >>> np.testing.assert_allclose(sub.centers, grid.centers)
    >>> np.testing.assert_allclose(sub["mass.sum"], [3, 5])
    """


register_annotation_names(BinNDResult=BinNDResult)

# Register core columns only after binding the host result type.
from .builtins import basic as _basic  # noqa: E402, F401
