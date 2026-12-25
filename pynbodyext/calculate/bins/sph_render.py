"""SPH-smoothed views of a binned result: ``bins.sph_render["mass.sum"]``.

A normal query answers "what is in this cell" by counting the particles that fall
inside it.  The same query through :attr:`BinNDResult.sph_render` answers it by
*smearing* each particle with its SPH kernel instead, so a cell borrows from its
neighbours and the map is smooth where the strict binning was noisy::

    bins.sph_render["count"]  # kernel-integrated particle count
    bins.sph_render["mass.sum"]  # per-cell mass, smoothed
    bins.s.sph_render["vz.mean@mass"]  # stars only, mass-weighted mean vz

Semantics
---------
The query grammar does not change — ``"<field>.<transform>.<stat>@<weight>"``, as
parsed by :func:`~.statistics.parse_pipeline_key` — and neither does what the parts
mean.  Only cell membership changes: a particle at separation ``r`` from a cell
contributes with the weight

.. math::  w_{ij} = W(r_{ij}, h_i)\\, V_{\\rm cell}\\, [\\text{@weight}]

where ``W`` is pynbody's kernel (normalised so that ``∫ W dV = 1``), ``h_i`` is the
particle's smoothing length and ``V_cell`` the cell's volume (area, for a
two-dimensional projection).  The kernel times cell volume is dimensionless.  Two consequences of
that sum are worth knowing, because both differ from the strict query:

- **A render of a subregion is a genuine SPH estimate of that subregion**, so it
  includes the particles just outside the grid whose kernels reach in — the
  quantity in a cell is ``Σ`` over *neighbours*, not over the particles the grid
  happens to contain.  The totals agree with the particle number only when the
  grid contains every kernel.
- **The kernel is sampled at the cell centre, not integrated over the cell** (the
  kernel table supplies the value at the centre). Coarse sampling can miss
  small kernels or inflate their contribution. Raise ``smooth_floor`` or use a
  finer grid when that matters.

With those in mind:

- ``count`` is that sum — a *kernel-integrated* count, fractional by nature
  (``0.37`` particles may land in a cell), unlike ``bins["count"]``;
- ``sum`` is ``Σ_i w_ij f_i``, with the units of ``f`` times those of any explicit
  weight (so ``sph_render["vz.sum@mass"]`` is momentum per cell);
- ``mean`` is ``Σ w f / Σ w``. The RMS averages squares before taking the
  square root. The dispersion uses squared deviations from the local mean.
  All three retain the units of ``f`` even with an explicit weight;
- ``transform``s act on the *particle* values before smoothing, so
  ``"vz.abs.mean@mass"`` is the mass-weighted mean of ``|vz|``.

The default sampler visits every particle whose kernel reaches the cell centre.
One slab of particle and cell pairs supplies the scalar fields requested
together. Each normalized statistic uses its own finite pairs with
positive weights. Negative input weights are rejected for those statistics.
Sums can have signed weights. Empty sums and counts are zero.

    view = bins.sph_render
    maps = view.query("mass.density", "temp.mean@mass", "vz.mean@mass", "vz.disp@mass")
    median = view.stat("vz", "median", weight="mass", method="inverted_cdf")

The historical weighted interpolation (``p50``, ``median``) and the left
inverse of the weighted empirical distribution (``icdf50``) have distinct
keys. Grouped queries reuse the paired samples without retaining the full
set of neighbours after a slab is complete. The particle loop is implemented
in ``cpp/image/scatter.cpp`` and has a NumPy fallback.

Derived quantities
------------------
The view answers the result's *derived* properties too, wherever smoothing leaves
their meaning alone:

- ``<field>.density`` — the strict suffix with the smoothed numerator, so
  ``"mass.sum.density"`` is a kernel-smoothed mass per cell over that same cell
  measure, in the units ``bins["mass.sum.density"]`` carries (and ``"count.density"``,
  ``"mass.density"`` and ``"density"`` work as they do on the result);
- a property registered ``allow_sph=True`` — its own callback runs again, against
  the queries above, so there is no second definition of it to keep in step.
  ``gas_fraction`` and ``number_density`` ship that way.  The flag belongs on a
  per-cell function of what the callback reads: a ratio of two ``mass.sum`` maps
  becomes the ratio of two SPH maps, but a cumulative sum or a statistic of the
  strict particle census would mean something else once cells borrow from their
  neighbours;
- geometry (``measure``) — the grid's own, identical either way.

A derived property that is not declared sph-renderable is refused by name, rather
than answered with the strict map and left to look smoothed.

Relationship to pynbody's other renderers
-----------------------------------------
Both samplers use pynbody's kernel tables. The default samples at every
supported cell centre. To reproduce pynbody's own pixel assignment and
single-precision accumulators, choose ``sampling="pynbody"`` explicitly for
count, sum, mean or RMS. The two footprints can differ even when the kernel
table and particle data agree. The upstream sampler has no dispersion or
quantile operation.

A renderer estimates a field, ``Σ_i q_i W_i m_i/ρ_i``, while this view
estimates a cell total, ``V_cell Σ_i q_i W_i``. A volume-weighted mean
therefore needs a per-particle volume field. For direct comparison, use
the same smoothing lengths as the upstream density estimator::

    sim["vol"] = sim["mass"] / sim["rho"]
    bins.sph_render(sampling="pynbody")["vz.mean@vol"]

Computing ``rho`` can require a k-d tree and is unavailable on some mixed
particle sets. The view only reads it if requested.

Requirements
------------
- **Two or three spatial axes.**  The bin axes must be ``x``, ``y`` and — for a
  three-dimensional result — ``z``, all distinct.  A radial or temperature axis
  has no SPH geometry to render onto.
- **Evenly spaced bins** (``mode="linear"``), because the renderer works on the
  cell grid: ``V_cell`` is a single number.  Anything else raises.
- **An SPH snapshot.**  Every particle needs a smoothing length.  By default it is
  read as ``sim["smooth"]``, which pynbody fills in from the particle distribution
  when a *single family* has none on disk — so ``bins.gas.sph_render[...]`` works
  on any snapshot — but a *mixed* set must carry one for every family it contains
  and says so when it cannot.  ``bins.sph_render(smooth="kdtree")`` derives one
  for the whole set instead, which is the only way to render a mixed set.  Zeros
  or non-finite values are rejected rather than rendered.

``pynbody.sph`` is imported on first use, so importing the bins package stays
light.

Where the pieces live
---------------------
This module is the *view*: it decides which engine answers a statistic, walks the
cell slabs, and hands the result back in the bins' own axis order.  The parts a
maintainer is likely to reach for live beside it:

- :mod:`._sph.geometry` — the plan (validated axes, particle positions, smoothing
  lengths, periodic box), the per-axis grid a scatter needs, the periodic images
  that can reach the grid, and the wrap/axis-order conventions.
- :mod:`._sph.scatter` — the pair engines: the compiled one through
  ``pynbodyext._native``, the NumPy fallback, and the kernel lookup both weigh with.
- :mod:`._sph._pynbody_render` — the upstream comparison sampler.
"""

from __future__ import annotations

import warnings
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from pynbodyext.util.arrays import has_negative_weight

from ._sph import scatter as _sph_scatter, upstream as _sph_upstream
from ._sph._pynbody_render import projected_kernel_sum, volume_kernel_sum
from ._sph.geometry import SPATIAL, images, layout, slab_grid, smoothing_floor, to_axis_order, wrap_offsets
from ._sph.scatter import pairs_for_slab
from .arrays import BinsArray
from .builtins import reductions
from .extensions import BinQuery, _bind_key, _definition, _resolving, density_numerator, query_name
from .model import BinResultModel
from .query import DensityResolver, PipelineStatKey, QueryCache, evaluate_derived
from .statistics import (
    PIPELINE_PARSER,
    RMS,
    Mean,
    Sum,
    _prepare_support,
    get_statistic,
    parse_pipeline_key,
    resolved_queries,
    with_method,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pynbody.sph.kernels import KernelBase

    from ._sph.geometry import SlabGrid
    from ._stat_core import BinStatisticBase
    from .prepared import PreparedSPH
    from .result import BinNDResult

__all__ = ["BinSphRenderMixin", "SphRender"]

# The settings cache owns only factory views. Track every live view separately,
# without retaining grids, temporary renders or weak references in pickles.
_LIVE_RENDERS: weakref.WeakKeyDictionary[BinSphRenderMixin, weakref.WeakSet[SphRender]] = weakref.WeakKeyDictionary()

#: Statistics available with upstream pixel assignment.
_SUM_STATISTICS = (Sum, Mean, RMS)

#: Rows of cells the scatter engine handles at a time.  Peak memory is set by the
#: particle-cell pairs inside one slab, so this trades passes over the particles
#: for memory.
_SLAB_ROWS = 32

#: Target pairs per slab. A single crowded row may exceed this budget.
_PAIR_BUDGET = 1_000_000

#: Particle-cell pairs in one scatter before we warn about the cost.
_ENTRY_WARNING = 50_000_000

#: Where a render gets its smoothing lengths: the snapshot's own array, or a
#: derivation over the whole particle set.  See
#: :func:`pynbodyext.calculate.bins._sph.geometry.smooth_array`.
_SMOOTH_SOURCES = ("snapshot", "kdtree")

#: Sentinel for :meth:`SphRender.__call__`, meaning "keep this view's setting".
_INHERIT = object()

#: Queries with a shared particle column, transform pipeline and weight.
_Group = tuple[str, tuple[str, ...], str | None]


@dataclass(slots=True)
class _Column:
    """One transformed particle field and its own weights within a query batch."""

    stats: list[BinStatisticBase]
    values: np.ndarray
    weights: np.ndarray | None
    units: Any
    weight_units: Any
    power: np.ndarray | None = None

    def split_extreme_weights(self, rows: np.ndarray | slice) -> None:
        """Avoid overflow on multiplying a large physical weight by the kernel."""
        if self.weights is not None and self.weights.dtype == np.float64:
            magnitude = np.abs(self.weights[rows])
            if np.any((magnitude > 2.0**500) | ((magnitude > 0) & (magnitude < 2.0**-500))):
                self.weights, self.power = np.frexp(self.weights)

    def gather(
        self, cells: np.ndarray, source: np.ndarray, kernel: np.ndarray, size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Apply this field's finite mask before choosing per-cell weight scales."""
        values = self.values[source].astype(float, copy=False)
        weights = kernel if self.weights is None else kernel * self.weights[source]
        active = np.isfinite(values) & np.isfinite(weights) & (weights != 0)
        if not active.all():
            cells, values, weights = cells[active], values[active], weights[active]
        shift = None
        if self.power is not None:
            weights, shift = _sph_scatter.scale_pairs(cells, weights, self.power[source[active]], size)
        return cells, values, weights, shift


def _cache_path(cache: str | Path | None) -> Path | None:
    if cache is None or cache == "memory":
        return None
    if not isinstance(cache, (str, Path)) or not str(cache):
        raise ValueError("Use a cache directory, 'memory' or None.")
    return Path(cache).resolve()


def _source(smooth: str | None, prepared: PreparedSPH | None, cache: Path | None) -> str:
    if prepared is not None:
        from .prepared import PreparedSPH

        if not isinstance(prepared, PreparedSPH):
            raise TypeError("Use prepare_sph to prepare smoothing lengths.")
        if cache is not None or (smooth is not None and smooth != prepared.smooth):
            raise ValueError("Choose prepared lengths or a cache directory and use the matching smoothing source.")
        return prepared.smooth
    return "snapshot" if smooth is None else smooth


class SphRender:
    """Kernel-smoothed queries over a binned result.

    Reached as :attr:`BinNDResult.sph_render`; see the module docstring for what a
    query means here and which results support it.

    Parameters
    ----------
    result : BinNDResult
        The binned result whose particles are rendered.  Its ``model.sim`` is the
        particle set — a family sub-result (``bins.s``) renders only that family.
    kernel : str, pynbody.sph.kernels.KernelBase or None, optional
        SPH kernel, by pynbody name (``"CubicSpline"``, ``"WendlandC2"``) or as an
        instance; ``None`` takes pynbody's configured default.
    smooth_floor : float or scalar length, default: 0.0
        Lower bound on the smoothing length. Plain numbers use the grid unit.
    wrap : bool, default: True
        Whether to repeat particles across a periodic ``boxsize``, as pynbody's
        renderer does. Turning it off omits periodic copies.
    sampling : {"center", "pynbody"}, default: "center"
        Use every supported cell centre, or request upstream assignment for
        a comparison of kernel sums and their ratios.
    workers : int or None
        Limit independent upstream projections. None uses at most four workers.
        Set 1 for serial execution. Custom kernel instances run serially.
        Each image retains its original particle order for every worker count.
    prepared : PreparedSPH or None
        Reuse lengths from prepare_sph on the same ordered particle set.
        The smoothing source defaults to the prepared source when supplied.
    cache : path, "memory" or None
        Optionally reuse verified smoothing lengths in a local directory.
        None and "memory" keep the live view in memory. Choose either a
        directory or a prepared input. Rebuild the view after snapshot edits.
    smooth : {"snapshot", "kdtree"}, default: "snapshot"
        Where the smoothing lengths come from.  ``"snapshot"`` reads
        ``sim["smooth"]``: on-disk values where the snapshot has them, and
        pynbody's k-d tree estimate for a single family that has none.  A *mixed*
        particle set (gas plus collisionless families) cannot be read that way,
        because pynbody refuses a block only some families carry; ``"kdtree"``
        uses the same neighbour search as :func:`pynbody.sph.smooth` on the
        selected particles. It borrows the tree without reclassifying the
        snapshot field. It ignores on-disk values, so the numbers differ from
        ``"snapshot"`` wherever the snapshot has them.

    Notes
    -----
    A cell holds ``Σ_i q_i W_i V_cell`` in the strict query's units.
    pynbody's own ``ImageRenderer`` estimates
    a *field* instead (``Σ_i q_i W_i m_i/ρ_i``) and differs by the cell measure —
    reach for it for a physical field, for this view for a cell census.  The
    module docstring derives the relation, and shows that pynbody's
    volume-weighted mean is one per-particle weight away::

        sim["vol"] = sim["mass"] / sim["rho"]
        bins.sph_render(sampling="pynbody")["vz.mean@vol"]

    Examples
    --------
    Compare two tracers at one sky position. Equal mass and unequal volume
    weights give different mean line-of-sight velocities.

    >>> import numpy as np
    >>> import pynbody
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(gas=2)
    >>> sim["pos"].units = "kpc"
    >>> sim["mass"] = SimArray([1., 1.], "Msol")
    >>> sim["smooth"] = SimArray([0.4, 0.4], "kpc")
    >>> sim["vz"] = SimArray([-4., 4.], "km s^-1")
    >>> sim["vol"] = SimArray([1., 3.], "kpc^3")
    >>> bins = (Bin1D("x", -1.5, 1.5, 3) @ Bin1D("y", -1.5, 1.5, 3))(sim)
    >>> assert bins.sph_render["mass.sum"][1, 1] > 0
    >>> np.testing.assert_allclose(bins.gas.sph_render["vz.mean@mass"][1, 1], 0.)
    >>> np.testing.assert_allclose(bins.sph_render["vz.mean@vol"][1, 1], 2.)
    """

    def __init__(
        self,
        result: BinNDResult,
        *,
        kernel: str | KernelBase | None = None,
        smooth_floor: float = 0.0,
        wrap: bool = True,
        smooth: str | None = None,
        sampling: str = "center",
        workers: int | None = None,
        prepared: PreparedSPH | None = None,
        cache: str | Path | None = None,
    ) -> None:
        self._workers = _sph_upstream.worker_count(workers)
        self._prepared = prepared
        self._cache = _cache_path(cache)
        smooth = _source(smooth, prepared, self._cache)
        if smooth not in _SMOOTH_SOURCES:
            raise ValueError(f"smooth must be one of {list(_SMOOTH_SOURCES)}; got {smooth!r}.")
        if sampling not in ("center", "pynbody"):
            raise ValueError("sampling must be 'center' or 'pynbody'.")
        self._result = result
        self._kernel_spec = kernel
        self._smooth_floor = smoothing_floor(smooth_floor, result.model)
        self._wrap = bool(wrap)
        self._smooth_source = smooth
        self._sampling = sampling
        self._renders: dict[str, BinsArray] = {}
        self._statistics = QueryCache()
        self._pending: list[str] = []
        self._bound: dict[str, Any] = {}
        self._plan: dict[str, Any] | None = None
        # The strict query's density definition, reading its numerator from here.
        self._density_cache = QueryCache()
        self._density_resolver = DensityResolver(result, self._density_cache, self.__getitem__)
        _LIVE_RENDERS.setdefault(result, weakref.WeakSet()).add(self)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _LIVE_RENDERS.setdefault(self._result, weakref.WeakSet()).add(self)

    def __repr__(self) -> str:
        return f"<SphRender {self._kernel_spec!r} of {self._result!r}>"

    def __call__(
        self,
        *,
        kernel: Any = _INHERIT,
        smooth_floor: Any = _INHERIT,
        wrap: Any = _INHERIT,
        smooth: Any = _INHERIT,
        sampling: Any = _INHERIT,
        workers: Any = _INHERIT,
        prepared: Any = _INHERIT,
        cache: Any = _INHERIT,
    ) -> SphRender:
        """This view with some settings changed: ``bins.sph_render(smooth="kdtree")``.

        The view is what a result hands out, so this is how the constructor's
        options are reached from the query spelling.  Anything left out keeps this
        view's value, and the result caches the answer — so
        ``bins.sph_render(smooth="kdtree")`` is one object, whose renders are cached
        with it, however many times it is asked for.

        Parameters
        ----------
        kernel, smooth_floor, wrap, smooth, sampling, workers, prepared, cache : optional
            As in :class:`SphRender`.  ``smooth="kdtree"`` is the one that changes
            what a render can be answered at all: it derives a smoothing length for
            every particle, which a *mixed* particle set needs.

        Returns
        -------
        SphRender
            A view over the same result, configured as asked.

        Examples
        --------
        >>> bins.sph_render(smooth="kdtree")["gas_fraction"]  # doctest: +SKIP
        >>> bins.sph_render(smooth_floor=1.0, kernel="WendlandC2")["count"]  # doctest: +SKIP
        """
        if smooth is _INHERIT:
            smooth = self._smooth_source if prepared is _INHERIT or prepared is None else None
        return self._result._sph_render_view(
            kernel=self._kernel_spec if kernel is _INHERIT else kernel,
            smooth_floor=self._smooth_floor if smooth_floor is _INHERIT else smooth_floor,
            wrap=self._wrap if wrap is _INHERIT else wrap,
            smooth=smooth,
            sampling=self._sampling if sampling is _INHERIT else sampling,
            workers=self._workers if workers is _INHERIT else workers,
            prepared=self._prepared if prepared is _INHERIT else prepared,
            cache=self._cache if cache is _INHERIT else cache,
        )

    def invalidate(self) -> None:
        """Keep already-held render views in sync with changed grid definitions."""
        self._plan = None
        self._bound = {}
        self._renders.clear()
        self._statistics.clear()
        self._density_cache.clear()

    # ------------------------------------------------------------------ query
    def __getitem__(self, key: str | BinQuery[Any]) -> BinsArray:
        """Render one query, e.g. ``"mass.sum"``, ``"count"``, ``"vz.mean@mass"``.

        Parameters
        ----------
        key : str
            A per-bin query in the usual grammar, or ``"count"`` for the
            kernel-integrated particle count.

        Returns
        -------
        BinsArray
            The smoothed values on the result's own bin grid, so ``.image``,
            ``.plot`` and the image layer work unchanged.  Besides the per-particle
            queries this answers ``"<field>.density"`` and any derived property
            registered ``allow_sph=True`` — the callback runs again against the
            smoothed queries, so e.g. ``"gas_fraction"`` is the ratio of the two
            *kernel-integrated* masses.  See the module docstring.

        Notes
        -----
        ``@<field>`` takes any per-particle array the snapshot carries, so any
        definition of a weighted average is one assignment away — a
        volume-weighted mean, the weighting pynbody's own renderers use, is::

            sim["vol"] = sim["mass"] / sim["rho"]
            bins.sph_render["vz.mean@vol"]

        That one is slow — ``rho`` is an SPH density from the k-d tree — and it is
        unavailable on a mixed particle set, unlike ``@mass``, which the snapshot
        already has.
        """
        if isinstance(key, str):
            if key in self._renders:
                return self._renders[key]
            return self.query(key)[key]
        return self._resolve_named(key)

    def _resolve_named(self, key: str | BinQuery[Any]) -> BinsArray:
        name = query_name(key)
        cached = self._renders.get(name)
        if cached is not None:
            if isinstance(key, BinQuery):
                _definition(key)
            return cached
        bound = self._bound
        with _resolving(name, self._pending, bound):
            rendered = self._derived(key)
        if bound is self._bound:
            self._renders[name] = rendered
        return rendered

    def stat(
        self,
        field: str,
        statistic: str,
        *,
        weight: str | None = None,
        transforms: list[str] | None = None,
        method: str | None = None,
    ) -> BinsArray:
        """Request a literal particle field and optional named weight, with an explicit percentile method."""
        token = with_method(statistic, method)
        stat = get_statistic(token)
        if stat is None:
            raise KeyError(f"Unknown statistic {statistic!r}.")
        if not isinstance(field, str) or not field:
            raise ValueError("Provide a nonempty SPH field name.")
        if weight is not None and (not isinstance(weight, str) or not weight):
            raise ValueError("Provide an SPH weight field name.")
        stat.validate_weight(weight is not None)
        steps = transforms or []
        label = PipelineStatKey(field, tuple(steps), token, weight).name
        self._batch({label: (field, steps, stat, weight)})
        return self._renders[label]

    def query(self, *keys: str, method: str | None = None) -> dict[str, BinsArray]:
        """Share cell-centred geometry across fields and statistics within each slab.

        Returned keys preserve the request. A method override changes percentile
        labels in the saved subset, e.g. ``v.icdf50@mass`` for the inverse CDF.
        Density numerators participate in the same pass. Each field retains its
        own finite mask, weight scale and units. Derived callbacks and explicit
        upstream rendering can require separate passes.
        """
        requested: dict[str, tuple[str, list[str], BinStatisticBase, str | None]] = {}
        resolved = resolved_queries(keys, method)
        local = {}
        densities = []
        for _, original, query in resolved:
            if original in self._renders:
                local[original] = self._renders[original]
                continue
            if query is None and (base := DensityResolver.strip(original)) is not None:
                densities.append(original)
                label = density_numerator(base)
                if label in self._renders:
                    continue
                parsed = parse_pipeline_key(label)
            else:
                label, parsed = original, query
            if label == "count":
                requested[label] = ("", [], Sum("sum"), None)
            elif parsed is None:
                local[label] = self._resolve_named(label)
            else:
                requested[label] = parsed
        if requested:
            self._batch(requested)
        for label in densities:
            local[label] = self._resolve_named(label)
        return {key: local[label] if label in local else self._renders[label] for key, label, _ in resolved}

    def _batch(self, queries: dict[str, tuple[str, list[str], BinStatisticBase, str | None]]) -> None:
        groups: dict[_Group, dict[PipelineStatKey, tuple[BinStatisticBase, str]]] = {}
        aliases = []
        for name, (field, steps, stat, weight) in queries.items():
            if type(stat) not in reductions.GROUPED_STATISTICS and not vars(type(stat)).get("sph_batch"):
                raise NotImplementedError(f"sph_render does not support the {stat.key!r} statistic.")
            if self._sampling == "pynbody" and type(stat) not in _SUM_STATISTICS:
                raise ValueError("sampling='pynbody' supports only count, sum, mean and rms.")
            key = PipelineStatKey(field, tuple(steps), PIPELINE_PARSER.canonical_stat(stat), weight)
            if self._statistics.get(key) is None:
                group = (field, key.transforms, weight)
                groups.setdefault(group, {}).setdefault(key, (stat, name))
            aliases.append((key, name, stat.key))
        if groups:
            columns = [
                self._prepare(group, [stat for stat, _ in missing.values()]) for group, missing in groups.items()
            ]
            if self._sampling == "pynbody":
                workers = self._workers if self._kernel_spec is None or isinstance(self._kernel_spec, str) else 1
                if workers > 1:
                    # Build pynbody's shared kernel table before entering the worker pool.
                    self._kernel(projected=len(self._layout()["present"]) == 2).get_samples(dtype=np.float32)
                results = _sph_upstream.batch(columns, self._render_cells, workers)
            else:
                results = self._scatter(columns, self._layout())
            for ((field, _, _), missing), column, arrays in zip(groups.items(), columns, results, strict=True):
                self._store(field, missing, column, arrays)
        for key, name, mode in aliases:
            answer = self._statistics.statistic(key, name, mode)
            assert answer is not None
            self._renders[name] = answer

    def _prepare(self, group: _Group, stats: list[BinStatisticBase]) -> _Column:
        field, transforms, weight = group
        sim = self._result.model.sim
        source = sim[field] if field else np.ones(len(sim))
        column = sim[weight] if weight is not None else None
        if np.ma.is_masked(column):
            raise ValueError("An SPH weight field cannot be masked. Use zero weights for omitted samples.")
        values, weights, units = _prepare_support(
            source,
            list(transforms),
            column,
            borrow_float32=self._sampling == "center" and _sph_scatter.native_pair_builder() is not None,
        )
        plan = self._layout()
        if values.shape != plan["smooth"].shape or (weights is not None and weights.shape != values.shape):
            raise ValueError("SPH scatter requires one scalar value and weight per particle.")
        if weights is not None:
            if not np.isfinite(weights).all():
                weights = np.where(np.isfinite(weights), weights, 0.0)
            if any(stat.version == 0 and type(stat) is not Sum for stat in stats) and has_negative_weight(weights):
                raise ValueError("Weight values must be nonnegative.")
        return _Column(stats, values, weights, units, getattr(column, "units", None))

    def _store(
        self,
        field: str,
        missing: dict[PipelineStatKey, tuple[BinStatisticBase, str]],
        column: _Column,
        arrays: list[np.ndarray],
    ) -> None:
        plan = self._layout()
        for (key, (stat, name)), array in zip(missing.items(), arrays, strict=True):
            result = BinsArray._from_values(
                self._result,
                to_axis_order(array, plan, self._result.model.axes),
                name=name,
                field=field or None,
                mode=stat.key,
                copy=False,
                provenance={"sampling": self._sampling, **PIPELINE_PARSER.percentile_info(stat)},
            )
            output_units = stat.output_units(column.units, column.weight_units)
            if output_units is not None:
                result.units = output_units
                result.sim = self._result.model.sim
            self._statistics.put(key, result)

    # ---------------------------------------------------------------- derived
    def _derived(self, key: str | BinQuery[Any]) -> BinsArray:
        """Answer a key that is not a per-particle query.

        Three kinds reach here.  ``<field>.density`` divides a smoothed map by the
        cell measure, because a density is a per-cell ratio and the grid is the
        one the strict query uses.  A property registered ``allow_sph=True`` runs
        its own callback — the very one the strict result runs — against a model
        whose queries come back smoothed.  Geometry (``measure``) is the grid's
        own, identical either way, so it is passed through unchanged.
        """
        base = DensityResolver.strip(key) if isinstance(key, str) else None
        if base is not None:
            return self._density(str(key), base)

        spec = type(self._result)._extensions.get_derived_spec(self._result, key)
        if spec is None:
            raise KeyError(
                f"Unknown sph_render query {key!r}; use 'count', a '<field>.<stat>' query, a "
                "'<field>.density' query, or a derived property the result declares allow_sph=True."
            )
        if spec.allow_sph:
            recipe = _bind_key(key, (), self._bound)
            return evaluate_derived(
                self._result, spec, _SphModel(self._result.model, self), name=query_name(key), recipe=recipe
            )
        if spec.scope == "geometry":
            return self._result[key]
        raise KeyError(
            f"{key!r} is a derived property that is not declared sph-renderable.  Register it with "
            "allow_sph=True if it is a per-cell function of the quantities it reads; a smoothed "
            "version of it would otherwise mean something else."
        )

    def _density(self, key: str, base: str) -> BinsArray:
        """``<field>.density``: the smoothed map divided by the cell measure.

        Reuses :class:`~.query.DensityResolver` — the strict query's own definition
        of the suffix — with this view as its numerator source, so ``"mass.density"``,
        ``"mass.sum.density"`` and ``"count.density"`` behave exactly as they do on
        the result, only smoothed.
        """
        return self._density_resolver.resolve(key, base)

    def _sibling(self, model: BinResultModel) -> SphRender:
        """A view of a sub-result, with this view's own settings."""
        owner = model.owner
        if owner is None:
            raise RuntimeError(f"sph_render reached a sub-result of {model!r} with no owning result.")
        return SphRender(
            owner,
            kernel=self._kernel_spec,
            smooth_floor=self._smooth_floor,
            wrap=self._wrap,
            smooth=self._smooth_source,
            sampling=self._sampling,
            workers=self._workers,
            cache=self._cache,
        )

    def _scatter(self, columns: list[_Column], plan: dict[str, Any]) -> list[list[np.ndarray]]:
        """Reduce kernel-weighted neighbours, including periodic images, one slab at a time."""
        grid = slab_grid(plan)
        shape = grid.shape
        # The layout already checks for positive lengths. Only a nonzero
        # floor needs a separate column for this read-only pair builder.
        smoothing = plan["smooth"] if self._smooth_floor == 0 else self._smoothing(plan["smooth"])
        kernel = self._kernel(projected=len(shape) == 2)
        particle, shift = images(plan, smoothing)
        if not len(particle):
            return [[np.full(shape, 0.0 if type(stat) is Sum else np.nan) for stat in col.stats] for col in columns]
        # In spatial order every plane, including xz, is a basic column slice.
        # With no periodic offsets the selected rows are sorted and distinct.
        axes = grid.columns
        coords = plan["position"][:, axes[0] : axes[-1] + 1 : axes[1] - axes[0]]
        shifted = plan["boxsize"] is not None and np.any(shift)
        rows: np.ndarray | slice = particle
        if not shifted and particle[-1] - particle[0] + 1 == len(particle):
            rows = slice(int(particle[0]), int(particle[-1]) + 1)
        position = coords[rows]
        if shifted:
            # Advanced indexing made a private copy for the periodic images.
            position += shift
        del shift
        smoothing = smoothing[rows]
        support = 2.0 * smoothing
        for col in columns:
            col.split_extreme_weights(rows)
        first = columns[0]
        shared = len(columns) > 1 or first.power is not None
        # The existing builder carries one double per pair. For shared geometry
        # use that slot for the original particle row (also for periodic images).
        # Keep the single-field path borrowing the selected values and weights.
        fused = _sph_scatter.additive_builder(columns, len(particle), grid)
        value = weight = None
        out = [[np.empty(shape, dtype=float) for _ in col.stats] for col in columns]
        row = grid.strides[0]
        for low, high, selected in self._slabs(position, support, grid):
            slab_cells = (high - low) * row
            if fused is not None:
                totals = _sph_scatter.slab_sums(
                    fused,
                    columns,
                    rows,
                    position,
                    smoothing,
                    support,
                    selected,
                    grid,
                    low,
                    high,
                    kernel,
                    plan["measure"],
                )
                if totals is not None:
                    for i, outputs in enumerate(out):
                        outputs[0][low:high] = totals[i].reshape(high - low, row)
                    del totals, selected
                    continue
            if value is None or weight is None:
                value = particle.astype(float) if shared else first.values[rows]
                weight = np.broadcast_to(1.0, value.shape) if shared or first.weights is None else first.weights[rows]
            cell, data, contribution = pairs_for_slab(
                position[selected],
                smoothing[selected],
                support[selected],
                value[selected],
                weight[selected],
                grid,
                low,
                high,
                kernel,
                plan["measure"],
            )
            active = (contribution != 0) & np.isfinite(contribution) & np.isfinite(data)
            cell, data, contribution = cell[active], data[active], contribution[active]
            del active
            if shared:
                data = data.astype(np.intp)
            for col, outputs in zip(columns, out, strict=True):
                if shared:
                    index, x, w, shift_power = col.gather(cell, data, contribution, slab_cells)
                else:
                    index, x, w, shift_power = cell, data, contribution, None
                batch = self._reduce_slab(col.stats, x, index, w, slab_cells, shift_power)
                for reduced, output in zip(batch, outputs, strict=True):
                    output[low:high] = np.asarray(reduced, dtype=float).reshape((high - low, *shape[1:]))
                del x, index, w, shift_power, batch
            del cell, data, contribution, selected
        return out

    @staticmethod
    def _reduce_slab(
        stats: list[BinStatisticBase],
        values: np.ndarray,
        cell: np.ndarray,
        weights: np.ndarray,
        size: int,
        shift: np.ndarray | None,
    ) -> list[np.ndarray]:
        """Share normalized reductions and restore the physical scale of additive quantities."""
        normalized = [stat for stat in stats if stat.version == 0 and type(stat) is not Sum]
        batch = iter(reductions.grouped_statistics(normalized, values, cell, weights, size) if normalized else [])
        results = []
        for stat in stats:
            if type(stat) is Sum:
                # Kernel totals include empty cells as zero.
                reduced = np.bincount(cell, weights=values * weights, minlength=size)
                if shift is not None:
                    reduced = np.ldexp(reduced, shift)
            elif stat.version == 0:
                reduced = next(batch)
            else:
                # Plugins may write to their arguments. Keep the shared sample intact.
                actual = np.ldexp(weights, shift[cell]) if shift is not None else weights.copy()
                reduced = stat.sph_batch(values.copy(), cell.copy(), actual, size)
            if np.shape(reduced) != (size,):
                raise ValueError(f"SPH batch result must have shape ({size},).")
            results.append(reduced)
        return results

    @staticmethod
    def _slabs(
        position: np.ndarray, support: np.ndarray, grid: SlabGrid
    ) -> Iterator[tuple[int, int, np.ndarray | slice]]:
        """Keep complete cells together while limiting the temporary pair arrays."""
        rows = grid.shape[0]
        # Each particle contributes its transverse footprint to a contiguous
        # range of rows. Count the start and end once, then sum along the grid.
        footprint = np.ones(len(position))
        for axis in range(1, len(grid.shape)):
            footprint *= np.minimum(np.ceil(2.0 * support / grid.widths[axis]) + 1, grid.shape[axis])
        first = np.floor((position[:, 0] - support - grid.origins[0]) / grid.widths[0])
        stop = np.ceil((position[:, 0] + support - grid.origins[0]) / grid.widths[0])
        first = first.clip(0, rows, out=first).astype(np.intp)
        stop = stop.clip(0, rows, out=stop).astype(np.intp)
        changes = np.bincount(first, weights=footprint, minlength=rows + 1)
        changes -= np.bincount(stop, weights=footprint, minlength=rows + 1)
        pairs = np.cumsum(changes[:-1])
        entries = float(pairs.sum())
        if entries > _ENTRY_WARNING:
            warnings.warn(
                f"this sph_render scatters about {entries / 1e6:.0f} million particle-cell pairs: the smoothing "
                "lengths are large next to the cells. Use a coarser grid to reduce the cost.",
                UserWarning,
                stacklevel=3,
            )
        slabs = []
        low, size = 0, 0.0
        for index, count in enumerate(pairs):
            if index > low and (index - low >= _SLAB_ROWS or size + count > _PAIR_BUDGET):
                slabs.append((low, index))
                low, size = index, 0.0
            size += count
        slabs.append((low, rows))
        return _sph_scatter.slab_selections(first, stop, slabs, projected=len(grid.shape) == 2)

    # ------------------------------------------------------------------ plan
    def _layout(self) -> dict[str, Any]:
        """Validate the result once, and cache what a render needs from it."""
        if self._plan is not None:
            return self._plan
        prepared = self._prepared
        if self._cache is not None:
            from .prepared import prepare_sph

            prepared = prepare_sph(self._result.model.sim, smooth=self._smooth_source, cache=self._cache)
        self._plan = layout(self._result.model, wrap=self._wrap, smooth_source=self._smooth_source, prepared=prepared)
        return self._plan

    def _kernel(self, *, projected: bool) -> Any:
        from pynbody.sph import kernels

        kernel = kernels.create_kernel(self._kernel_spec)
        return kernel.projection() if projected else kernel

    def _smoothing(self, smooth: np.ndarray) -> np.ndarray:
        return smooth if self._smooth_floor == 0 else np.maximum(smooth, self._smooth_floor)

    # ----------------------------------------------------------------- render
    def _render_cells(self, quantity: np.ndarray) -> np.ndarray:
        """Kernel sum of *quantity*, in the order the cell grid is indexed here."""
        plan = self._layout()
        if len(plan["present"]) == 2:
            return self._render_projected(quantity, plan)
        return self._render_volume(quantity, plan)

    def _render_projected(self, quantity: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
        r"""Project along the missing axis with pynbody's C renderer.

        The column render uses pynbody's projected kernel (``∫W dz``), so the
        quantity pynbody accumulates is ``Σ_i q_i W_2D(r_ij, h_i)`` — the same
        convention pynbody uses for its own images, with ``mass``/``rho`` set to
        one so that nothing is weighted twice.  Multiplying by the cell area makes
        the weight dimensionless, and by the cell measure we keep the units of the
        strict query rather than pynbody's per-area ones.

        The private call itself lives in
        :mod:`pynbodyext.calculate.bins._sph._pynbody_render`.
        """
        first, second = plan["present"]
        coord = {"x": 0, "y": 1, "z": 2}
        position = plan["position"]
        first_axis, second_axis = plan["axes"][first], plan["axes"][second]

        rendered = projected_kernel_sum(
            nx=first_axis.nbins,
            ny=second_axis.nbins,
            x_range=(float(first_axis.edges[0]), float(first_axis.edges[-1])),
            y_range=(float(second_axis.edges[0]), float(second_axis.edges[-1])),
            x=position[:, coord[first]],
            y=position[:, coord[second]],
            z=position[:, 2],
            smoothing=self._smoothing(plan["smooth"]),
            quantity=quantity,
            kernel=self._kernel(projected=True),
            wrap_x=wrap_offsets(first_axis, plan["boxsize"]),
            wrap_y=wrap_offsets(second_axis, plan["boxsize"]),
        )
        return rendered * plan["measure"]

    def _render_volume(self, quantity: np.ndarray, plan: dict[str, Any]) -> np.ndarray:
        r"""Render onto the 3-D cell grid with pynbody's own renderer.

        Same convention as the projected path — pynbody's kernel, ``mass``/``rho``
        set to one so nothing is weighted twice, multiplied by the cell volume to
        keep the units of the strict query.

        The private call itself lives in
        :mod:`pynbodyext.calculate.bins._sph._pynbody_render`.
        """
        axes = plan["axes"]
        position = plan["position"]
        bounds = {prop: (float(axes[prop].edges[0]), float(axes[prop].edges[-1])) for prop in SPATIAL}

        volume = volume_kernel_sum(
            nbins=(axes["x"].nbins, axes["y"].nbins, axes["z"].nbins),
            bounds=(bounds["x"], bounds["y"], bounds["z"]),
            coordinates=(position[:, 0], position[:, 1], position[:, 2]),
            smoothing=self._smoothing(plan["smooth"]),
            quantity=quantity,
            kernel=self._kernel(projected=False),
            wrap=(
                wrap_offsets(axes["x"], plan["boxsize"]),
                wrap_offsets(axes["y"], plan["boxsize"]),
                wrap_offsets(axes["z"], plan["boxsize"]),
            ),
        )
        return volume * plan["measure"]


class BinSphRenderMixin:
    """Provides the :attr:`sph_render` view for :class:`~.result.BinNDResult`.

    See Also
    --------
    BinNDResult : Inspect measured columns and grid geometry.

    Notes
    -----
    Access `result.sph_render` on the binned result to request a smoothed
    field. Check particle smoothing lengths, kernel and boundary treatment
    before comparing the map with a direct bin sum.

    Examples
    --------
    Supply smoothing lengths in the position units before evaluating the map.

    >>> import pynbody
    >>> from pynbodyext.calculate import Bin1D
    >>> sim = pynbody.new(star=3)
    >>> sim["pos"].units, sim["mass"].units = "kpc", "Msol"
    >>> sim["pos"][:, 0] = [0.5, 1.5, 2.5]
    >>> sim["mass"][:] = [2., 4., 6.]
    >>> x = Bin1D("x", 0, 3, 3)
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> sim["smooth"] = SimArray([0.4, 0.4, 0.4], "kpc")
    >>> plane = (x @ Bin1D("y", -1.5, 1.5, 3))(sim)
    >>> rendered = plane.sph_render["mass.sum"]
    >>> assert rendered.shape == (3, 3)
    >>> assert np.nansum(rendered.in_units("Msol")) > 0
    """

    def _invalidate_sph(self) -> None:
        for view in _LIVE_RENDERS.get(self, ()):
            view.invalidate()

    def _measured_renders(self):
        for (kernel, floor, wrap, smooth, sampling, *_), view in self.__dict__.get("_sph_render_views", {}).items():
            if view._renders:
                label = kernel if isinstance(kernel, (str, type(None))) else type(kernel).__name__
                yield (
                    f"sph(kernel={label},floor={floor},wrap={wrap},smooth={smooth},sampling={sampling})",
                    view._renders,
                )

    @property
    def sph_render(self) -> SphRender:
        """Kernel-smoothed queries over this result: ``bins.sph_render["mass.sum"]``.

        The same queries as ``bins[...]``, with particles smeared by their SPH
        kernel instead of counted in their cell: cells borrow from their
        neighbours, so a noisy map comes out smooth and a sparse one keeps its
        neighbours' signal.  ``bins.s.sph_render[...]`` does it for one family or
        sub-result.

        By default all statistics use the same kernel support at the cell
        centres. To compare count, sum, mean and RMS to upstream pixel
        assignment, use ``bins.sph_render(sampling="pynbody")``. The
        result's derived properties join in too: ``"mass.sum.density"``, and any
        property registered ``allow_sph=True`` such as ``"gas_fraction"``, which
        is then the ratio of the kernel-integrated masses.

        Notes
        -----
        A render answers "how much of this query lands in the cell", so the units
        are the strict query's own: ``count`` is a kernel-integrated *number of
        particles* — fractional by nature — and ``mass.sum`` is a mass.
        :class:`pynbody.sph.renderers.ImageRenderer` answers a different question,
        "what is the value of the field here" (it accumulates
        ``Σ_i q_i W_i m_i/ρ_i``), which is what to reach for when you want a
        temperature or density map rather than a cell census; the two differ by
        the cell's measure for the same sampling. The module docstring works the
        relation out and shows how to reproduce pynbody's volume-weighted mean::

            sim["vol"] = sim["mass"] / sim["rho"]  # the volume a particle takes
            bins.sph_render(sampling="pynbody")["vz.mean@vol"]

        Returns
        -------
        SphRender
            A view; index it with a query such as ``"mass.sum"``, ``"count"`` or
            ``"vz.median"``, ``"vz.mean@mass"``, or a derived key such as
            ``"mass.sum.density"``.  See :class:`SphRender` for what each part
            means and which results can be rendered.  The view is callable to
            change its settings — ``bins.sph_render(smooth="kdtree")`` — which is
            how a *mixed* particle set gets rendered.

        Raises
        ------
        ValueError
            If the result is not two or three spatial axes with evenly spaced
            bins, or the snapshot has no smoothing lengths.  Raised on the first
            query, not on this property.

        Examples
        --------
        >>> bins.sph_render["count"]  # doctest: +SKIP
        >>> bins.sph_render["vz.median"]  # doctest: +SKIP
        >>> bins.sph_render["mass.sum.density"]  # doctest: +SKIP
        >>> bins.sph_render(smooth="kdtree")["gas_fraction"]  # doctest: +SKIP
        >>> bins.sph_render["vz.mean@vol"]  # doctest: +SKIP
        >>> bins.s.sph_render["vz.mean"]  # doctest: +SKIP
        """
        return self._sph_render_view()

    def _sph_render_view(
        self,
        *,
        kernel: str | KernelBase | None = None,
        smooth_floor: float = 0.0,
        wrap: bool = True,
        smooth: str | None = None,
        sampling: str = "center",
        workers: int | None = None,
        prepared: PreparedSPH | None = None,
        cache: str | Path | None = None,
    ) -> SphRender:
        """A :class:`SphRender` over this result, cached by its settings.

        The default view lives in the same cache as the configured ones, so
        ``bins.sph_render is bins.sph_render`` and
        ``bins.sph_render(smooth="kdtree") is bins.sph_render(smooth="kdtree")`` —
        which matters because a render keeps the plan it built, and deriving
        smoothing lengths is not free.
        """
        views = self.__dict__.setdefault("_sph_render_views", {})
        owner = cast("BinNDResult", self)
        floor = smoothing_floor(smooth_floor, owner.model)
        workers = _sph_upstream.worker_count(workers)
        cache = _cache_path(cache)
        smooth = _source(smooth, prepared, cache)
        key = (kernel, floor, wrap, smooth, sampling, workers, prepared, cache)
        render = views.get(key)
        if render is None:
            render = SphRender(
                owner,
                kernel=kernel,
                smooth_floor=floor,
                wrap=wrap,
                smooth=smooth,
                sampling=sampling,
                workers=workers,
                prepared=prepared,
                cache=cache,
            )
            views[key] = render
        return render


class _SphModel:
    """A :class:`~.model.BinResultModel` whose queries come back smoothed.

    A derived property is written once, against the query API — ``result["mass.sum"]``,
    ``result.gas["count"]`` — so handing the callback this wrapper instead of the
    model answers the smoothed version of the same property, with no second
    definition of it anywhere.  Sub-result access (``.gas``, ``.star``) recurses to
    that sub-result's own render, so a family ratio smooths each family with its own
    particles.  Anything that is not a query of this view (a model attribute, an
    axis) is passed through untouched.
    """

    def __init__(self, model: BinResultModel, render: SphRender) -> None:
        self._model = model
        self._render = render

    def __getitem__(self, key: str) -> BinsArray:
        return self._render[key]

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._model, name)
        if isinstance(value, BinResultModel):
            return _SphModel(value, self._render._sibling(value))
        return value
