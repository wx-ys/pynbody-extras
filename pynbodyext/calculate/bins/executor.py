"""Execution of :class:`BinND` into a binned result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.kernels.intervals import stable_rows

from ._membership import assign_labels
from .axis_materializer import AxisMaterializer
from .columns import is_projection
from .extensions import BinQuery, decode_key
from .model import BinResultModel
from .result import BinNDResult, SubBinNDResult

if TYPE_CHECKING:
    from pynbodyext.calculate.runtime.context import ExecutionContext
    from pynbodyext.calculate.runtime.input import NodeInput

    from .axes import BinAxis
    from .nodes import _BinNodeBase


@dataclass(frozen=True)
class MaterializedBinAxes:
    axes: tuple[BinAxis, ...]
    values: tuple[Any, ...]


@dataclass(frozen=True)
class BinParticleAssignment:
    bin_data: np.ndarray
    bin_indptr: np.ndarray
    particle_bin: np.ndarray
    valid_mask: np.ndarray


class BinExecutor:
    def __init__(self, calculator: _BinNodeBase) -> None:
        self._calculator = calculator
        self._axis_materializer = AxisMaterializer()

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> BinNDResult:
        """Build a live grid for the active selection and evaluate its requested eager queries."""
        sim = input.active_sim
        materialized = self.resolve_axes(sim, ctx=ctx, input=input)
        result = self.build_result(
            sim, materialized.axes, materialized.values, source_sim=input.sim_raw, scope_signature=input.cache_token
        )
        # Eager queries can call calculators through batch() or pynbody selectors.
        # Let those calls see this frame only while the Bin is executing.
        result._eager_context = ctx if input.pipeline_managed else None
        try:
            active = self._calculator.active
            for index, encoded in enumerate(active):
                if is_projection(encoded):
                    result._query_service.project_calculator(encoded)
                    continue
                key = decode_key(encoded)
                if isinstance(key, CalculatorBase) and index + 1 < len(active):
                    following = active[index + 1]
                    if is_projection(following) and following[1] == key._checked_signature().hash:
                        result._query_service.apply(key, _prepare=True)
                        continue
                if not (isinstance(key, (str, BinQuery)) or callable(key)):
                    raise TypeError(f"Unsupported active key {key!r}.")
                result[key]
        finally:
            result._eager_context = None
        return result

    def resolve_axes(
        self, sim: Any, *, ctx: ExecutionContext | None = None, input: NodeInput | None = None
    ) -> MaterializedBinAxes:
        """Materialize all axes and their particle values, rejecting duplicate axis aliases."""
        materialized_axes: list[BinAxis] = []
        values: list[Any] = []
        aliases: set[str] = set()

        for index, spec in enumerate(self._calculator._axes_for_concat()):
            axis, axis_values = self._axis_materializer.materialize(spec, sim, ctx=ctx, input=input, index=index)
            if axis.alias in aliases:
                raise ValueError(f"Duplicate bin axis alias {axis.alias!r}.")
            aliases.add(axis.alias)
            materialized_axes.append(axis)
            values.append(axis_values)

        return MaterializedBinAxes(axes=tuple(materialized_axes), values=tuple(values))

    def build_result(
        self,
        sim: Any,
        axes: tuple[BinAxis, ...],
        values: tuple[Any, ...],
        *,
        source_sim: Any | None = None,
        scope_signature: Any = None,
        parent: BinNDResult | None = None,
    ) -> BinNDResult:
        """Assign particles to the supplied axes and build a live grid or a subset grid."""
        assignment = self.assign_particles(axes, values, len(sim))
        model = BinResultModel(
            sim=sim,
            source_sim=sim if source_sim is None else source_sim,
            axes=axes,
            bin_data=assignment.bin_data,
            bin_indptr=assignment.bin_indptr,
            particle_bin=assignment.particle_bin,
            valid_mask=assignment.valid_mask,
            calculator=self._calculator,
            scope_signature=scope_signature,
            parent=parent._model if parent is not None else None,
            owner=None,
        )
        cls = BinNDResult if parent is None else SubBinNDResult
        return cls(model=model)

    def spawn_result(self, parent: BinNDResult, subset: Any) -> SubBinNDResult:
        """Reassign a particle subset on the parent's fixed axes and link it to the root grid."""
        parent.model.require_particle_frame()
        context = parent.root._eager_context
        values = tuple(
            self._axis_materializer._resolve_source(spec, subset, ctx=context).values
            for spec in self._calculator._axes_for_concat()
        )
        result = self.build_result(
            subset,
            tuple(parent.axes),
            values,
            source_sim=parent.source_sim,
            scope_signature=parent.model.scope_signature,
            parent=parent.root,
        )
        if not isinstance(result, SubBinNDResult):
            raise TypeError("spawned BinND result was not a SubBinNDResult")
        return result

    def assign_particles(
        self, axes: tuple[BinAxis, ...], values: tuple[Any, ...], n_particles: int
    ) -> BinParticleAssignment:
        """Return BinParticleAssignment(bin_data, bin_indptr, particle_bin, valid_mask) in CSR format.

        ``bin_data[bin_indptr[i] : bin_indptr[i+1]]`` gives the particle indices
        assigned to flat bin *i*.
        """
        particle_bin, valid_mask = assign_labels(axes, values, n_particles)
        total_nbins = int(np.prod(tuple(axis.nbins for axis in axes), dtype=int))
        counts, bin_data = stable_rows(particle_bin, valid_mask, total_nbins)
        bin_indptr = np.empty(total_nbins + 1, dtype=np.intp)
        bin_indptr[0] = 0
        np.cumsum(counts, out=bin_indptr[1:])

        return BinParticleAssignment(
            bin_data=bin_data, bin_indptr=bin_indptr, particle_bin=particle_bin, valid_mask=valid_mask
        )
