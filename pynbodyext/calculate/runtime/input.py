"""Scoped node input and raw runtime result containers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import numpy as np
from pynbody.snapshot.copy_on_access import CopyOnAccessSimSnap
from pynbody.snapshot.subsnap import FamilySubSnap

if TYPE_CHECKING:
    from weakref import ReferenceType

    from pynbody.family import Family

    from pynbodyext.calculate.result.result import ResultNode, ValueSummary

    from .selection_observations import SelectionBinding, SelectionRecorder
    from .transform_scope import PipelineTransformScope

HandleT = TypeVar("HandleT")


class _SelectedFamilyView(FamilySubSnap):
    """Keep native family reads, but reject a global array hiding the requested field."""

    def _get_array(self, name: str, index: Any = None, always_writable: bool = False) -> Any:
        # Check at read time, including reads delegated by a further slice.
        # A sibling calculation can populate a global array after selection.
        root = self.ancestor
        while True:
            if name in root.family_keys(self._unifamily) and name in root.keys():
                raise ValueError(
                    f"Global field {name!r} shadows the stored {self._unifamily.name} field. "
                    "Run the family measurement separately on a freshly loaded snapshot."
                )
            if not isinstance(root, CopyOnAccessSimSnap):
                break
            # A cache fork can copy the shadowing value without copying both
            # names. Check its source as well, without triggering field loads.
            root = root._copy_from.ancestor
        return super()._get_array(name, index, always_writable)


@dataclass(slots=True)
class FilterResult:
    """Raw result of a filter calculation.

    The filtered simulation view is derived lazily from source_sim and mask
    so runtime cache entries do not keep a strong reference to a subsnap.

    Examples
    --------
    Use a snapshot sim with two stars and one gas particle.

    >>> from pynbodyext.filters import FamilyFilter
    >>> from pynbodyext.properties import ParamSum
    >>> selected = ParamSum("mass").filter(FamilyFilter("star"))
    >>> assert selected(sim) == sim.star["mass"].sum()
    """

    mask: Any
    source_sim: Any
    mask_summary: ValueSummary | None = None
    artifacts: dict[str, Any] = field(default_factory=dict)
    family: Family | None = field(default=None, kw_only=True)
    _filtered_sim: Any = field(default=None, init=False, repr=False)
    _filtered_sim_ready: bool = field(default=False, init=False, repr=False)

    _observation: tuple[ReferenceType[SelectionRecorder], str, int | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def filtered_sim(self) -> Any:
        """Build and reuse the filtered view, including direct consumers of this raw result."""
        return self.view_for(None)

    def view_for(self, binding: SelectionBinding | None) -> Any:
        """Materialize the selected view and record its use when selection observations are active."""
        sim = self._materialize_view()
        if binding is not None:
            binding.consume(self, sim)
        elif self._observation is not None:
            ref, node_id, parent_id = self._observation
            if (recorder := ref()) is not None:
                recorder.consume_direct(node_id, parent_id, self, sim)
        return sim

    def _materialize_view(self) -> Any:
        if self._filtered_sim_ready:
            return self._filtered_sim

        mask = self.mask
        shape = getattr(mask, "shape", None)
        dtype = getattr(mask, "dtype", None)

        if (
            shape is not None
            and dtype is not None
            and len(shape) == 1
            and shape[0] == len(self.source_sim)
            and np.dtype(dtype) != np.dtype(np.bool_)
        ):
            try:
                mask = mask.astype(np.bool_, copy=False)
            except TypeError:
                mask = mask.astype(np.bool_)

        if self.family is None:
            self._filtered_sim = self.source_sim[mask]
        else:
            # Only explicit family constraints reach here, so the mask is a
            # subset of this family. Avoid an extra indexed view for a full
            # family. For a narrower selection keep the parent's order and
            # duplicates before requesting pynbody's native field lookup.
            view = _SelectedFamilyView(self.source_sim, self.family)
            if len(view) != np.count_nonzero(mask):
                view = _SelectedFamilyView(self.source_sim[mask], self.family)
            self._filtered_sim = view
        self._filtered_sim_ready = True
        return self._filtered_sim

    @property
    def cache_token(self) -> tuple[int, int]:
        """Stable token for this selection within one run."""
        return (id(self.source_sim), id(self.mask))


@dataclass(slots=True)
class TransformResult(Generic[HandleT]):
    """Raw result of a transform calculation.

    Attributes
    ----------
    handle : HandleT
        Underlying transformation handle, if one was created.
    target : Any
        Object on which the transformation acted.
    sim_after : Any
        Resulting simulation frame or transformed view.
    revertible : bool
        Whether the change can be undone through the handle.
    artifacts : dict[str, Any]
        Additional output metadata recorded by the transformation.

    See Also
    --------
    pynbodyext.calculate.TransformChain : Apply ordered steps in one scope.

    Notes
    -----
    Subsequent operations use sim_after as their active frame, which can share particles
    with the target. Keep the handle until any requested cleanup has finished. Check
    revertible before assuming the original frame can be recovered.

    Examples
    --------
    Use a detached simulation sim. The public transform exposes its reversible handle.

    >>> import numpy as np
    >>> from pynbodyext.transforms import ShiftPosTo
    >>> before = sim["pos"].copy()
    >>> handle = ShiftPosTo(np.array([1.0, 0.0, 0.0]))(sim)
    >>> handle.revert()
    >>> assert np.allclose(sim["pos"], before)
    """

    handle: HandleT
    target: Any
    sim_after: Any
    revertible: bool = True
    artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class NodeInput:
    """Active simulation view and scope state for node evaluation.

    Attributes
    ----------
    sim_raw : Any
        Simulation supplied before view composition.
    sim_current : Any
        Current simulation or restricted view.
    selection : FilterResult or None
        Selection metadata for this scope.
    transform : TransformResult[Any] or None
        Frame transformation state.
    mutation_generation : int
        Mutation counter used to separate incompatible states.
    upstream : dict[str, ResultNode]
        Value supplied by an upstream dependency.
    pipeline_managed : bool
        Whether a pipeline manages scope lifetime.
    transform_owner : PipelineTransformScope or None
        Owner responsible for the active frame change.
    selection_binding : SelectionBinding or None
        Bound selection information when available.

    Notes
    -----
    Read active_sim for the effective particle view. Reading the original
    snapshot directly can bypass an upstream selection.

    Examples
    --------
    Follow the active view after applying a selection on a mixed snapshot sim.

    >>> from pynbodyext.calculate import NodeInput, FilterResult
    >>> import numpy as np
    >>> mask = np.asarray(sim["mass"]) < 6
    >>> root = NodeInput(sim, sim)
    >>> child = root.with_selection(FilterResult(mask, sim))
    >>> assert len(child.active_sim) == mask.sum() and root.active_sim is sim
    """

    sim_raw: Any
    sim_current: Any
    selection: FilterResult | None = None
    transform: TransformResult[Any] | None = None
    mutation_generation: int = 0
    upstream: dict[str, ResultNode] = field(default_factory=dict)
    pipeline_managed: bool = False
    transform_owner: PipelineTransformScope | None = None
    selection_binding: SelectionBinding | None = None

    @property
    def active_sim(self) -> Any:
        """Simulation object visible to the current node."""
        if self.selection is not None:
            return self.selection.view_for(self.selection_binding)
        return self.sim_current

    @property
    def cache_token(self) -> tuple[int, int, tuple[int, int] | None, int | None, int]:
        """Input-state token used as part of runtime cache keys."""
        transform_id = id(self.transform.handle) if self.transform is not None else None
        selection_token = self.selection.cache_token if self.selection is not None else None
        return (id(self.sim_raw), id(self.sim_current), selection_token, transform_id, self.mutation_generation)

    @property
    def scope_cache_token(self) -> tuple[int, int, tuple[int, int] | None, int | None]:
        """Input-scope token excluding mutation generations."""
        transform_id = id(self.transform.handle) if self.transform is not None else None
        selection_token = self.selection.cache_token if self.selection is not None else None
        return (id(self.sim_raw), id(self.sim_current), selection_token, transform_id)

    @property
    def observed_scope_cache_token(self) -> tuple[int, int, tuple[int, int] | None]:
        """Input-scope token for observer-validated cache entries.

        Transform identity is intentionally excluded: observer-derived field
        generations decide whether a transformed scope invalidates a cached
        value. The active simulation object and selection remain part of the
        scope because they change the population being measured.
        """
        selection_token = self.selection.cache_token if self.selection is not None else None
        return (id(self.sim_raw), id(self.sim_current), selection_token)

    def with_transform(self, result: TransformResult[Any]) -> NodeInput:
        """Return a copy after applying a transform result."""
        generation = result.artifacts.get("mutation_generation", self.mutation_generation)
        return replace(self, transform=result, sim_current=result.sim_after, mutation_generation=generation)

    def with_selection(self, result: FilterResult, binding: SelectionBinding | None = None) -> NodeInput:
        """Return a copy with an active filter selection."""
        return replace(self, selection=result, selection_binding=binding)

    def with_mutation_generation(self, generation: int) -> NodeInput:
        """Return a copy with an updated mutation generation."""
        if self.mutation_generation == generation:
            return self
        return replace(self, mutation_generation=generation)
