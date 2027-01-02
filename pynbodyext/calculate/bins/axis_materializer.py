"""Materialise :class:`BinAxis` objects from a simulation and a :class:`Bin1D` spec."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units as pynbody_units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.runtime.transform_scope import PipelineTransformScope
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import (
    array_unit_source,
    boundary_values,
    quantity_scale,
    quantity_values,
    scaled_values,
    split_cosmological_unit,
)

from ._axis_edges import _equaln_edges
from ._query_forms import query_form
from ._scope import require_reversible, scoped_bin_calculator
from .axes import BIN_ALGORITHMS, BinAxis, _as_1d_array

if TYPE_CHECKING:
    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput

    from .nodes import Bin1D


def _finite_minmax(values: Any) -> tuple[float, float]:
    arr = np.asarray(values)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("Cannot infer bin range from an array with no finite values.")
    return float(np.min(finite)), float(np.max(finite))


def _check_calibration(value: Any, context: dict[str, float], *, target: Any = None) -> bool:
    """Require an active scale for each supplied axis factor and report differences."""
    if not pynbody_units.has_unit(value) or not hasattr(value, "conversion_context"):
        return False
    source = value.conversion_context()
    if not source or source == context:
        return False
    _, a, h = split_cosmological_unit(value.units if target is None else target)
    different = False
    for key, power in (("a", a), ("h", h)):
        if not power or key not in source:
            continue
        if key not in context:
            raise ValueError(f"Axis calibration requires the active snapshot's {key}.")
        different |= source[key] != context[key]
    return different


def _coerce_bound_value(value: Any, source: ResolvedAxisSource) -> float:
    """Convert scalar ranges through their own physical scale into the active axis."""
    if isinstance(value, str):
        value = pynbody_units.Unit(value)
    if isinstance(value, pynbody_units.UnitBase) or pynbody_units.has_unit(value):
        if not pynbody_units.has_unit(source.unit_source):
            raise ValueError("A physical bin limit requires an axis with units.")
        target = source.unit_source.units
        if isinstance(value, pynbody_units.UnitBase):
            return float(value.in_units(target, **source.context))
        # Never fill a missing target scale from the limit's own snapshot.
        _check_calibration(value, source.context, target=target)
        value = quantity_values(value, target, **source.context)
    return float(value)


def _coerce_edges_like(edges: Any, source: Any) -> Any:
    # Recognise any array carrying physical units, not just SimArray.  A
    # sub-snapshot field access (e.g. ``halo["rxy"]``) returns an
    # ``IndexedSimArray`` — a distinct class that is *not* a ``SimArray``
    # subclass but does expose ``.units`` / ``.sim``.  Only checking
    # ``isinstance(source, SimArray)`` silently dropped those units, so the
    # bin edges became a plain ndarray and the derived measure/density lost
    # their dimensionality.
    if hasattr(source, "units") and getattr(source, "units", None) is not None and not isinstance(edges, SimArray):
        out = SimArray(edges)
        out.units = source.units
        if hasattr(source, "sim") and source.sim is not None:
            out.sim = source.sim
        return out
    return edges


def infer_alias(prop: Any, alias: str | None, index: int = 0) -> str:
    if alias is not None:
        return alias
    if isinstance(prop, str):
        return prop
    return f"dim{index}"


@dataclass(frozen=True, slots=True)
class _AxisResolver:
    """Read a coordinate or bound without changing the frame of its siblings."""

    active_sim: Any
    ctx: ExecutionContext | None
    input: NodeInput | None
    edge: tuple[str, ...] | None = None

    def calculator_value(self, node: CalculatorBase) -> Any:
        if self.ctx is None or self.input is None:
            return scoped_bin_calculator(node, self.ctx)(self.active_sim)
        require_reversible(node)
        # A direct transform parameter needs an owner too. Restore it before
        # evaluating the next bound or coordinate, even in an outer Pipeline.
        owner = PipelineTransformScope(restore=True)
        work = replace(self.input, pipeline_managed=True, transform_owner=owner)
        with owner.lifetime(self.ctx, node):
            return self.ctx.public_value(node, work, edge=self.edge)


@dataclass(frozen=True, slots=True)
class _AxisSpec:
    """Resolved geometry only. A grid owns selection, transforms and eager fields."""

    prop: Any
    include_rightmost: bool
    units: Any
    mode: Any
    edges: Any = None
    lows: Any = None
    highs: Any = None
    nbins: Any = None
    vmin: Any = None
    vmax: Any = None

    @classmethod
    def resolve(
        cls, plan: Bin1D, sim: Any, ctx: ExecutionContext | None, input: NodeInput | None, edge_prefix: tuple[str, ...]
    ) -> _AxisSpec:
        def value(name: str) -> Any:
            if not plan.has_dynamic_param(name):
                return getattr(plan, name)
            resolver = _AxisResolver(sim, ctx, input, (*edge_prefix, "init", name))
            return boundary_values(plan.resolve_param_with(resolver, name), name)

        # A mutable plan can change after construction.
        plan._check_axis_definition()
        common = (plan.prop, plan.include_rightmost, plan.units, plan.mode)
        if plan.edges is not None:
            return cls(*common, edges=value("edges"))
        if plan.lows is not None:
            return cls(*common, lows=value("lows"), highs=value("highs"))
        return cls(*common, nbins=value("nbins"), vmin=value("vmin"), vmax=value("vmax"))


@dataclass(frozen=True)
class ResolvedAxisSource:
    alias: str
    values: Any
    values_arr: np.ndarray
    unit_source: Any
    context: dict[str, float]


class AxisMaterializer:
    def materialize(
        self,
        plan: Bin1D,
        sim: Any,
        *,
        ctx: ExecutionContext | None = None,
        input: NodeInput | None = None,
        index: int = 0,
        edge_prefix: tuple[str, ...] = (),
    ) -> tuple[BinAxis, Any]:
        """Resolve an axis source and construct bins from edges, paired bounds or generated limits."""
        source = self._resolve_source(plan, sim, ctx=ctx, input=input, index=index)
        spec = _AxisSpec.resolve(plan, sim, ctx, input, edge_prefix)
        if plan.edges is not None:
            return self._materialize_from_edges(spec, source)
        if plan.lows is not None:
            return self._materialize_from_bounds(spec, source)
        return self._materialize_generated(spec, source)

    def _resolve_source(
        self,
        spec: Bin1D,
        sim: Any,
        *,
        ctx: ExecutionContext | None = None,
        input: NodeInput | None = None,
        index: int = 0,
    ) -> ResolvedAxisSource:
        prop = spec.prop
        if isinstance(prop, str):
            values = sim[prop]
        elif isinstance(prop, CalculatorBase):
            values = _AxisResolver(sim, ctx, input).calculator_value(prop)
        elif callable(prop):
            values = prop(sim)
        else:
            raise TypeError("Bin1D prop must be a string, callable, or CalculatorBase.")
        values_arr = _as_1d_array(values, name=f"axis {index} prop")
        alias = infer_alias(spec.prop, spec.alias, index)

        if len(values_arr) != len(sim):
            raise ValueError(f"axis {alias!r} prop length must match active sim length.")

        # A calculated coordinate can come from a different epoch. The grid
        # and its saved axes always belong to the active particle frame.
        context = sim.conversion_context() if hasattr(sim, "conversion_context") else {}
        unit_source = array_unit_source(values)
        masked = np.ma.is_masked(values)
        if not isinstance(prop, str) and _check_calibration(unit_source, context):
            scale = quantity_scale(unit_source, unit_source.units, **context)
            mask = np.ma.getmask(values)
            visible = np.where(mask, 0, values_arr) if masked else values_arr
            values_arr = scaled_values(visible, scale)
            unit_source = SimArray(values_arr, unit_source.units, sim=sim)
            values = np.ma.array(unit_source, mask=mask) if masked else unit_source

        # Keep row alignment for assignment. Only train on observed coordinates.
        if masked:
            values_arr = values_arr[~np.ma.getmaskarray(values)]
        return ResolvedAxisSource(alias, values, values_arr, unit_source, context)

    @staticmethod
    def _explicit_bounds(spec: _AxisSpec, source: ResolvedAxisSource, name: str, bounds: Any) -> np.ndarray:
        # Assignment uses raw coordinates. Check the resolved bounds before
        # np.asarray drops their units and a detached field loses the spec.
        target = getattr(source.unit_source, "units", None)
        message = f"Explicit {name} must use the current units of axis {source.alias!r} ({target})."
        if (
            spec.units is not None
            and pynbody_units.has_unit(source.unit_source)
            and pynbody_units.Unit(spec.units) != target
        ):
            raise ValueError(message)
        # A sequence of scalar SimArrays has no units attribute of its own.
        # Never iterate numeric arrays, which can have millions of edges.
        sequence = isinstance(bounds, (list, tuple)) or (isinstance(bounds, np.ndarray) and bounds.dtype.hasobject)
        values = bounds if sequence and not pynbody_units.has_unit(bounds) else (bounds,)
        for value in values:
            if pynbody_units.is_unit(value) or (
                pynbody_units.has_unit(value) and (target is None or value.units != target)
            ):
                raise ValueError(message)
            if _check_calibration(value, source.context):
                raise ValueError(f"Explicit {name} must use the current calibration of axis {source.alias!r}.")
        return _as_1d_array(bounds, name=name)

    def _build_axis(self, spec: _AxisSpec, source: ResolvedAxisSource, *, mins: Any, maxs: Any) -> tuple[BinAxis, Any]:
        return (
            BinAxis(
                alias=source.alias,
                prop=spec.prop,
                mins=mins,
                maxs=maxs,
                include_rightmost=spec.include_rightmost,
                units=spec.units,
            ),
            source.values,
        )

    def _materialize_from_edges(self, spec: _AxisSpec, source: ResolvedAxisSource) -> tuple[BinAxis, Any]:
        edges = self._explicit_bounds(spec, source, "edges", spec.edges)
        if edges.shape[0] < 2:
            raise ValueError("edges must contain at least two values.")
        if not np.all(np.asarray(edges)[1:] > np.asarray(edges)[:-1]):
            raise ValueError("edges must be strictly increasing.")
        edges = _coerce_edges_like(edges, source.unit_source)

        return self._build_axis(spec, source, mins=edges[:-1], maxs=edges[1:])

    def _materialize_from_bounds(self, spec: _AxisSpec, source: ResolvedAxisSource) -> tuple[BinAxis, Any]:
        lows = _coerce_edges_like(self._explicit_bounds(spec, source, "lows", spec.lows), source.unit_source)
        highs = _coerce_edges_like(self._explicit_bounds(spec, source, "highs", spec.highs), source.unit_source)

        return self._build_axis(spec, source, mins=lows, maxs=highs)

    @query_form("axes", "algorithms")
    def _materialize_generated(self, spec: _AxisSpec, source: ResolvedAxisSource) -> tuple[BinAxis, Any]:
        """Choose linear, logarithmic or quantile spacing for bin edges.

        Notes
        -----
        Linear spacing divides [min, max] into equal widths. Log spacing uses a constant ratio and
        requires positive bounds. Equaln and quantile use quantiles of finite in-range samples with the
        requested endpoints. Ties can prevent strictly increasing edges.

        Examples
        --------
        >>> import numpy as np
        >>> import pynbody
        >>> from pynbody.array import SimArray
        >>> from pynbodyext.calculate import Bin1D
        >>> sim = pynbody.new(star=2)
        >>> sim["pos"] = SimArray([[0.2, 0, 0], [0.4, 0, 0]], "kpc")
        >>> sim["mass"] = SimArray([1.0, 3.0], "Msol")
        >>> grid = Bin1D("x", 0.1, 10, 2, mode="log")(sim)
        >>> np.testing.assert_allclose(grid.edges, [0.1, 1, 10])
        """
        nbins = as_integer(spec.nbins, "nbins")

        vmin, vmax = spec.vmin, spec.vmax

        if vmin is None or vmax is None:
            low, high = _finite_minmax(source.values_arr)
            vmin = low if vmin is None else vmin
            vmax = high if vmax is None else vmax
        vmin = _coerce_bound_value(vmin, source)
        vmax = _coerce_bound_value(vmax, source)
        if vmin >= vmax:
            raise ValueError("vmin must be smaller than vmax.")

        mode = spec.mode
        if callable(mode):
            algorithm = mode
        else:
            try:
                algorithm = BIN_ALGORITHMS[str(mode)]
            except KeyError as exc:
                raise KeyError(f"Unknown bin mode {mode!r}.") from exc
        if algorithm is _equaln_edges:
            edges = _equaln_edges(source.values_arr, nbins, vmin, vmax, include_rightmost=spec.include_rightmost)
        else:
            edges = algorithm(source.values_arr, nbins, vmin, vmax)

        # Custom algorithms may return masked or unit-bearing boundaries too.
        edges = boundary_values(edges, "edges")
        edges = self._explicit_bounds(spec, source, "edges", edges)
        edges = _coerce_edges_like(edges, source.unit_source)
        if len(edges) != nbins + 1:
            raise ValueError("bin algorithm must return nbins + 1 edges.")
        if not np.all(np.asarray(edges)[1:] > np.asarray(edges)[:-1]):
            raise ValueError("bin edges must be strictly increasing.")

        return self._build_axis(spec, source, mins=edges[:-1], maxs=edges[1:])
