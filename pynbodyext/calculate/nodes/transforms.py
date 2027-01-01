"""Role base class for temporary simulation mutations.

:class:`TransformBase` is the standard base class for calculators that mutate
the active frame before downstream calculation and return a handle describing
the applied change.

In this project, most concrete transforms under :mod:`pynbodyext.transforms`
are written in dataclass style and implement :meth:`build_handle`. Real
examples include :class:`ShiftPosTo`, :class:`ShiftVelTo`,
:class:`AlignVec`, and :class:`WrapBox`.

Use :class:`TransformBase` when the node:

- changes coordinates, velocities, or another mutable field
- should run before another calculator
- returns a handle that can later be reverted or cleaned up
- represents a tracked mutating step in the execution graph

Recommended Authoring Style
---------------------------
For most new transforms in this codebase, prefer:

- :meth:`TransformBase.dataclass`
- :class:`Param` for runtime-resolved values
- :meth:`build_handle` as the main user hook
- returning a pynbody transformation handle when possible

If the returned handle already knows how to revert itself, custom cleanup is
often unnecessary.

Translation Example
-------------------
A simplified example in the same style as
:class:`pynbodyext.transforms.ShiftPosTo`::
    @TransformBase.dataclass
    class ShiftPosTo(TransformBase[Any]):
        mode: Param[Any] = Param(default="ssc", field_name="pos")

        def __post_init__(self):
            if isinstance(self.mode, str):
                self.mode = CenPos(self.mode)

        def build_handle(self, sim, target, params=None):
            cen = params.mode
            return GenericTranslation(target, "pos", -cen, description="PosToCenter")


    result = KappaRot().transform(ShiftPosTo("ssc")).run(sim)
    print(result.value)

Rotation Example
----------------
A vector-alignment transform in the style of
:class:`pynbodyext.transforms.AlignVec`::

    @TransformBase.dataclass
    class AlignVec(TransformBase[Any]):
        vector: Param[np.ndarray]
        up: np.ndarray | None = None

        def build_handle(self, sim, target, params=None):
            from pynbodyext.util.camera import alignment_basis

            normal, x, y = alignment_basis(params.vector, self.up)
            rotation = np.stack((x, y, normal))
            return target.rotate(rotation, description="AlignVec")

Measurement Versus Target
-------------------------
A transform may measure a parameter on one subset while mutating a wider
target. This is what :meth:`measure_with` is for::

    centred = ShiftPosTo("ssc").measure_with(FamilyFilter("star"))
    result = KappaRot().transform(centred).run(sim)
    print(result.value)

Revert Behavior
---------------
Transform cleanup is controlled by the selected revert policy.

Most transforms in this codebase return handles that already support
reversion, so the default cleanup path is often sufficient. Override
:meth:`cleanup` only when the handle is a plain custom object or needs
special reversal logic.

Validate parameters in :meth:`prepare_params` before applying a transform.
A Pipeline using ``collect_partial`` can then continue with its next named
output after a validation error. An apply hook that raises before returning
its handle leaves the frame uncertain and stops subsequent outputs.

Which Hook To Implement
-----------------------
Most :class:`TransformBase` subclasses should implement :meth:`build_handle`.

Use the runtime-level hooks only when the transform needs direct access to
the execution context, a custom measurement workflow, or explicit dependency
evaluation.

Notes
-----
If a transform appears to leak state, inspect the handle type and revert
policy.

If a transform seems to measure on the wrong subset, inspect its measure
filter and the resulting scope composition.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeAlias, TypeVar, cast

from pynbody.snapshot import SimSnap
from pynbody.transformation import Transformation

from pynbodyext.calculate.display import _INLINE_GRAPH_LIMIT, display_value
from pynbodyext.calculate.interfaces import _register_builtin_factory
from pynbodyext.calculate.params.fields import INIT_VALUES_ATTR, Param
from pynbodyext.calculate.result.enums import (
    BuiltinKinds,
    CachePolicy,
    EffectPolicy,
    RevertPolicy,
    normalize_revert_policy,
)
from pynbodyext.calculate.runtime import CalcRuntime, TransformRuntime
from pynbodyext.calculate.runtime.input import NodeInput, TransformResult
from pynbodyext.calculate.runtime.scopes import _filter_label
from pynbodyext.calculate.runtime.transform_scope import PipelineTransformScope

from .runtime_base import RuntimeCalculatorBase

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbodyext.calculate.runtime.context import ExecutionContext

    from .base import CalculatorBase
    from .filters import FilterBase

HandleT = TypeVar("HandleT")

TransformTarget: TypeAlias = SimSnap | Transformation


@dataclass(slots=True)
class TransformStep:
    """One step recorded inside a :class:`TransformChain` handle.

    Attributes
    ----------
    transform : TransformBase[Any]
        Transform invoked at this position in the chain.
    result : TransformResult[Any]
        Execution result holding the corresponding cleanup handle.

    See Also
    --------
    TransformChain : Undo the recorded steps in reverse order.

    Notes
    -----
    The result records the frame passed to the next operation. During cleanup the chain
    revisits steps in reverse order, skipping irreversible steps and handles already
    restored.

    Examples
    --------
    >>> import pynbody
    >>> import numpy as np
    >>> from pynbodyext.transforms import ShiftPosTo
    >>> from pynbodyext.calculate import TransformChain, TransformStep
    >>> sim = pynbody.new(2)
    >>> sim["pos"].units = "kpc"
    >>> shift = ShiftPosTo(np.array([1., 0., 0.]))
    >>> step, = TransformChain(shift)(sim)
    >>> assert isinstance(step, TransformStep) and step.transform is shift
    >>> step.result.handle.revert()
    >>> assert np.allclose(sim["pos"], 0)
    """

    transform: TransformBase[Any]
    result: TransformResult[Any]


class TransformBase(RuntimeCalculatorBase[TransformResult[HandleT], HandleT], Generic[HandleT]):
    """Base class for mutating calculators that return transform handles.

    Subclasses implement :meth:`build_handle`.  A handle may define ``revert()``
    to support automatic cleanup when the transform is used in a scoped
    calculator.

    Every subclass also accepts ``move_all`` (keyword-only, default ``True``) for
    free: it is declared once here and the dataclass decorator materialises it as
    a field of each subclass, so subclasses neither redeclare it nor lose their own
    positional parameters (``ShiftPosTo("ssc", move_all=False)``).

    Examples
    --------
    >>> from pynbodyext.transforms import ShiftPosTo
    >>> local = ShiftPosTo("com", move_all=False)
    >>> assert not local.move_all
    """

    frame_operation: ClassVar[str | None] = None
    node_kind = BuiltinKinds.TRANSFORM
    effect = EffectPolicy.MUTATING
    cacheable = False
    parallel_safe = False
    cache_policy = CachePolicy.NONE

    #: Whether the transform acts on the whole snapshot (the ancestor) instead of
    #: the current view.  Declared once, here: ``dataclass_calc`` appends it as a
    #: keyword-only dataclass field, so ``WrapBox(move_all=False)`` works, the type
    #: checker sees the parameter through this annotation, and subclasses do not
    #: repeat the declaration.  Keyword-only keeps the subclass's own positional
    #: parameters unchanged (``ShiftPosTo("ssc")``, ``WrapBox(None, "minirange")``).
    move_all: bool = Param.static(default=True, kw_only=True)

    def _init_dataclass_base(self) -> None:
        TransformBase.__init__(
            self,
            move_all=getattr(self, INIT_VALUES_ATTR, {}).get("move_all", True),
            name=getattr(self, "name", None),
            revert_policy=getattr(self, "revert_policy", RevertPolicy.ALWAYS),
            measure_filter=getattr(self, "measure_filter", None),
        )

    def __init__(
        self,
        *,
        move_all: bool = True,
        name: str | None = None,
        revert_policy: RevertPolicy | str | bool = RevertPolicy.ALWAYS,
        measure_filter: FilterBase | None = None,
    ) -> None:
        super().__init__(name=name)
        self.move_all = move_all
        self.revert_policy = normalize_revert_policy(revert_policy)
        self.measure_filter = measure_filter

    def signature_payload(self) -> Mapping[str, Any] | None:
        """Identity payload for hand-written (non-dataclass) transform subclasses.

        Decorated subclasses reach the same ``move_all`` through their fields.
        """
        payload: dict[str, Any] = {}
        if not self.move_all:
            payload["move_all"] = self.move_all
        return payload or None

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """Declare the optional filter that selects particles for measuring the transform."""
        return [] if self.measure_filter is None else [self.measure_filter]

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        fields = super()._repr_fields()
        if self.revert_policy != RevertPolicy.ALWAYS:
            fields.append(("revert", display_value(self.revert_policy)))
        if self.measure_filter is not None:
            fields.append(("measure", self.measure_filter))
        return fields

    def _step_labels(self) -> tuple[str, ...]:
        return (self.log_label,)

    def _repr_summary_rows(self) -> list[tuple[str, Any]]:
        rows = super()._repr_summary_rows()
        if self.revert_policy != RevertPolicy.ALWAYS:
            rows.append(("revert", display_value(self.revert_policy)))
        if self.measure_filter is not None:
            rows.append(("measure", _filter_label(self.measure_filter)))
        return rows

    def revert(self, policy: RevertPolicy | str | bool = RevertPolicy.ALWAYS) -> TransformBase[HandleT]:
        """Return a copy with a different revert policy."""
        return self._clone(revert_policy=normalize_revert_policy(policy))

    def measure_with(self, filt: FilterBase | None) -> TransformBase[HandleT]:
        """Return a copy that measures transform parameters on ``filt``."""
        return self._clone(measure_filter=filt)

    def with_filter(self, filt: FilterBase) -> TransformBase[HandleT]:
        """Measure this transform on a filtered view without narrowing downstream sim."""
        return self.measure_with(filt)

    def filter(self, filt: FilterBase) -> TransformBase[HandleT]:
        """Alias for measure_with() on transforms."""
        return self.measure_with(filt)

    def public_value(self, value: TransformResult[HandleT]) -> HandleT:
        """Expose the handle carried by a transform result."""
        return value.handle

    def materialize_public(self, ctx: ExecutionContext, value: HandleT) -> HandleT:
        """Pass the public transform handle through unchanged."""
        return value

    def resolve_target(self, input: NodeInput) -> Transformation | SimSnap:
        """Return the object that should be mutated by this transform."""
        if input.transform is not None and not input.pipeline_managed:
            # A compound native handle undoes its predecessor too. Keep a fully
            # retained chain on its original target, but separate temporary steps.
            retained = self.revert_policy == RevertPolicy.NEVER or (
                input.transform_owner is not None and not input.transform_owner.restore
            )
            if input.transform.revertible or retained:
                return input.transform.handle
        sim = input.active_sim
        return sim.ancestor if self.move_all and hasattr(sim, "ancestor") else sim

    def make_runtime(self, ctx: ExecutionContext, input: NodeInput) -> TransformRuntime:
        """Resolve the transform target and prepare a separate input for the measurement filter."""
        measure_input = input
        if self.measure_filter is not None:
            with ctx.phase(self, "measure_filter"):
                measure_input = ctx.select(self.measure_filter, input, role="transform_measure", edge=("measure_filter",))

        return TransformRuntime(
            ctx=ctx,
            input=input,
            node=self,
            measure_input=measure_input,
            measure_sim=measure_input.active_sim,
            target=self.resolve_target(input),
        )

    def prepare_params(self, sim: SimSnap, values: Mapping[str, Any]) -> Mapping[str, Any] | None:
        """Convert resolved dynamic values into apply params."""
        return super().prepare_params(sim, dict(values))

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve dynamic transform parameters on the selected measurement input."""
        transform_runtime = cast("TransformRuntime", runtime)
        return self.resolve_dynamic_params(transform_runtime.ctx, transform_runtime.measure_input)

    def prepare_resolved_params(self, runtime: CalcRuntime, values: dict[str, Any]) -> Any:
        """Prepare resolved transform parameters against the measurement simulation."""
        transform_runtime = cast("TransformRuntime", runtime)
        return self.prepare_params(transform_runtime.measure_sim, values)

    def build_handle(self, sim: SimSnap, target: TransformTarget, params: Mapping[str, Any] | None = None) -> HandleT:
        """Apply the transform and return a handle."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement apply(), build_handle(), _build_handle_runtime(), or compute()."
        )

    def apply(self, sim: SimSnap, target: TransformTarget, params: Mapping[str, Any] | None = None) -> HandleT:
        """Apply the transform and return a handle."""
        return self.build_handle(sim, target, params)

    def _build_handle_runtime(
        self, sim: SimSnap, target: TransformTarget, params: Any, ctx: ExecutionContext, input: NodeInput
    ) -> HandleT:
        return self.apply(sim, target, params)

    def compute(self, runtime: CalcRuntime, params: Any) -> HandleT:
        """Build the transform handle using the measurement simulation and the resolved target."""
        transform_runtime = cast("TransformRuntime", runtime)
        return self._build_handle_runtime(
            transform_runtime.measure_sim,
            transform_runtime.target,
            params,
            transform_runtime.ctx,
            transform_runtime.measure_input,
        )

    def _execute_in_scope(self, ctx: ExecutionContext, input: NodeInput) -> TransformResult[HandleT]:
        owner = input.transform_owner
        if type(self).execute is TransformChain.execute:
            return self.execute(ctx, input)
        start = len(owner.steps) if owner is not None else 0
        try:
            result = self.execute(ctx, input)
        except Exception:
            # Low-level execute overrides may apply a mutation without ever
            # delivering a handle to the standard compute/wrap lifecycle.
            if owner is not None and type(self).execute is not RuntimeCalculatorBase.execute:
                ctx.pipeline_frame_failed = True
            raise
        if owner is not None:
            if isinstance(self, TransformChain) and len(owner.steps) > start:
                self._confirm_returned_steps(ctx, owner, start, cast("tuple[TransformStep, ...]", result.handle))
            else:
                owner.confirm(ctx, self, result, start)
        if ctx.selection_recorder is not None and ctx.current_node is not None:
            ctx.selection_recorder.applied(self, ctx.current_node.node_id, result.handle, result.target)
        return result

    def sim_after_transform(self, sim: SimSnap, target: TransformTarget, handle: HandleT) -> SimSnap:
        """Return the active simulation view after applying the transform."""
        return sim

    def _sim_after_transform_runtime(
        self, sim: SimSnap, target: TransformTarget, handle: HandleT, ctx: ExecutionContext, input: NodeInput
    ) -> SimSnap:
        return self.sim_after_transform(sim, target, handle)

    def wrap_raw(self, runtime: CalcRuntime, computed: HandleT) -> TransformResult[HandleT]:
        """Record the handle, target, transformed simulation, reversibility and mutation generation."""
        transform_runtime = cast("TransformRuntime", runtime)
        sim_after = self._sim_after_transform_runtime(
            transform_runtime.input.active_sim,
            transform_runtime.target,
            computed,
            transform_runtime.ctx,
            transform_runtime.measure_input,
        )
        mutation_generation = transform_runtime.ctx.mutation.generation
        if transform_runtime.input.transform_owner is None:
            mutation_generation = transform_runtime.ctx.advance_mutation_generation(
                f"apply {self.log_label}", observed_phase="calculate"
            )
        return TransformResult(
            handle=computed,
            target=transform_runtime.target,
            sim_after=sim_after,
            revertible=self.is_revertible(computed),
            artifacts={"mutation_generation": mutation_generation},
        )

    def _requires_frame(self) -> bool:
        return self.revert_policy == RevertPolicy.ALWAYS

    def is_revertible(self, handle: HandleT) -> bool:
        """Whether ``handle`` can be cleaned up automatically."""
        return self.revert_policy == RevertPolicy.ALWAYS and hasattr(handle, "revert")

    def cleanup(self, ctx: ExecutionContext, handle: HandleT) -> None:
        """Revert a transform handle when it is revertible."""
        if self.is_revertible(handle):
            from pynbodyext.calculate.diagnostics.observer import observation_phase

            with observation_phase("revert"):
                handle.revert()  # type: ignore[attr-defined]
                if ctx.selection_recorder is not None:
                    ctx.selection_recorder.reverted(handle)
                ctx.advance_mutation_generation(f"revert {self.log_label}", observed_phase="revert")

    @classmethod
    def chain(cls, *transforms: TransformBase[Any]) -> TransformBase[Any]:
        """Create a transform chain from transform nodes."""
        return chain_transforms(*transforms)

    def then(self, transform: TransformBase[Any]) -> TransformBase[Any]:
        """Append another transform after this transform."""
        return chain_transforms(self, transform)


class TransformChain(TransformBase[tuple[TransformStep, ...]]):
    """Sequence of transform nodes executed in order and cleaned in reverse.

    Parameters
    ----------
    *transforms : TransformBase
        At least one transform, in application order.
    name : str, optional
        Label for the chain.

    Returns
    -------
    tuple of TransformStep
        Handles for the executed steps, in application order.

    See Also
    --------
    chain_transforms : Build a chain without a custom name.

    Notes
    -----
    Apply translations and rotations in the intended physical frame. The
    order can change the result. Check reversibility and revert policy
    before reusing the same mutable snapshot.

    Examples
    --------
    >>> from pynbodyext.calculate import TransformChain
    >>> from pynbodyext.transforms import ShiftPosTo, ShiftVelTo
    >>> centre, rest = ShiftPosTo("com"), ShiftVelTo("com")
    >>> chain = TransformChain(centre, rest)
    >>> assert chain.declared_dependencies() == [centre, rest]
    """

    signature_name = "pynbodyext.calculate.TransformChain"

    def __init__(self, *transforms: TransformBase[Any], name: str | None = None) -> None:
        if not transforms:
            raise ValueError("At least one transform must be provided.")
        super().__init__(name=name)
        for transform in transforms:
            if transform.kind != BuiltinKinds.TRANSFORM:
                raise TypeError(f"TransformChain only accepts transform nodes, got {type(transform)!r}")
        self.transforms = tuple(transforms)

    def measure_with(self, filt: FilterBase | None) -> TransformChain:
        """Apply measurement filters to individual steps before building the chain."""
        if filt is not None:
            raise TypeError("Apply measurement filters to individual transforms before chaining.")
        return self._clone(measure_filter=None)

    def declared_dependencies(self) -> list[CalculatorBase[Any, Any]]:
        """List the child transforms in application order."""
        if self.measure_filter is not None:
            raise TypeError("Apply measurement filters to individual transforms before chaining.")
        return list(self.transforms)

    def _repr_group(self) -> tuple[str, int]:
        return "transforms", len(self.transforms)

    def _step_labels(self, *, preview: bool = False) -> tuple[str, ...]:
        """Walk the declared sequence for display only. A repeated step runs again."""
        labels: list[str] = []
        pending = [iter(self.transforms)]
        visited = 0
        while pending:
            step = next(pending[-1], None)
            if step is None:
                pending.pop()
                continue
            if preview and (len(labels) == 4 or visited == _INLINE_GRAPH_LIMIT):
                labels.append("...")
                break
            visited += 1
            if isinstance(step, TransformChain):
                pending.append(iter(step.transforms))
            else:
                labels.append(step.log_label[:32] if preview else step.log_label)
        return tuple(labels)

    def _repr_graph_rows(self) -> list[tuple[str, Any]]:
        return [*super()._repr_graph_rows(), ("steps", " -> ".join(self._step_labels(preview=True)))]

    def _repr_fields(self) -> list[tuple[str | None, Any]]:
        return [("steps", len(self._step_labels())), *super()._repr_fields()]

    def _repr_summary_rows(self) -> list[tuple[str, Any]]:
        rows = super()._repr_summary_rows()
        rows.append(("steps", " -> ".join(self._step_labels())))
        return rows

    def build_handle(self, sim: SimSnap, target: TransformTarget, params: Any = None) -> tuple[TransformStep, ...]:
        """Reject single-handle construction because the chain runs its child transforms directly."""
        raise RuntimeError("TransformChain executes child transforms directly.")

    def execute(self, ctx: ExecutionContext, input: NodeInput) -> TransformResult[tuple[TransformStep, ...]]:
        """Apply transforms in sequence and return their steps with the final simulation state."""
        work = input
        if input.transform_owner is not None and self.revert_policy == RevertPolicy.NEVER:
            work = replace(input, transform_owner=PipelineTransformScope(restore=False))
        steps: list[TransformStep] = []
        try:
            with ctx.phase(self, "calculate"):
                for index, transform in enumerate(self.transforms):
                    result = ctx.raw_value(transform, work, edge=("transforms", str(index)))
                    if not isinstance(result, TransformResult):
                        raise TypeError("transform nodes must return TransformResult")
                    steps.append(TransformStep(transform=transform, result=result))
                    work = work.with_transform(result)

            last = steps[-1].result
            return TransformResult(
                handle=tuple(steps),
                target=last.target,
                sim_after=work.sim_current,
                revertible=any(step.result.revertible for step in steps),
                artifacts={"step_count": len(steps), "mutation_generation": ctx.mutation.generation},
            )
        except Exception:
            if steps and input.transform_owner is None:
                try:
                    with ctx.phase(self, "revert"):
                        self.cleanup(ctx, tuple(steps))
                    ctx.log("debug", f"cleaned up {len(steps)} steps after error in transform chain")
                except Exception as cleanup_error:
                    ctx.log("error", f"transform cleanup failed after error: {cleanup_error}")
            raise

    def _requires_frame(self) -> bool:
        return super()._requires_frame() and any(step._requires_frame() for step in self.transforms)

    def is_revertible(self, handle: tuple[TransformStep, ...]) -> bool:
        """Whether any step in the chain is revertible."""
        return any(step.result.revertible for step in handle)

    def _confirm_returned_steps(
        self, ctx: ExecutionContext, owner: PipelineTransformScope, start: int, steps: tuple[TransformStep, ...]
    ) -> None:
        """Place directly applied steps in receipt order among delegated steps."""
        recorded = {id(handle): i for i, (_, handle, _) in enumerate(owner.steps[start:], start)}
        before = len(owner.steps)
        pending = list(steps)
        # Later insertions cannot move the recorded positions still to visit.
        while pending:
            step = pending.pop()
            handle = step.result.handle
            if id(handle) in recorded:
                before = recorded[id(handle)]
            elif isinstance(step.transform, TransformChain) and step.transform.revert_policy != RevertPolicy.NEVER:
                pending.extend(handle)
            else:
                owner.applied(ctx, step.transform, handle, revertible=step.result.revertible, before=before)

    def cleanup(self, ctx: ExecutionContext, handle: tuple[TransformStep, ...]) -> None:
        """Clean up chain steps in reverse execution order."""
        seen_handles: set[int] = set()

        for step in reversed(handle):
            if not step.result.revertible:
                continue

            handle_obj = step.result.handle
            handle_id = id(handle_obj)
            if handle_id in seen_handles:
                ctx.log("debug", f"skip duplicate revert {step.transform.log_label}")
                continue
            seen_handles.add(handle_id)

            if getattr(handle_obj, "_reverted", False):
                ctx.log("debug", f"skip already reverted {step.transform.log_label}")
                continue

            cleanup = getattr(step.transform, "cleanup", None)
            if cleanup is None:
                continue

            from pynbodyext.calculate.diagnostics.observer import observation_phase

            with observation_phase("revert"):
                cleanup(ctx, handle_obj)

    def then(self, transform: TransformBase[Any]) -> TransformBase[Any]:
        """Append another transform after this chain."""
        return chain_transforms(*self.transforms, transform)


class TransformPlan(TransformChain):
    """Named alias for a planned transform chain.

    Parameters
    ----------
    *transforms : TransformBase
        Operations to apply in sequence.
    name : str, optional
        Label for the planned sequence.

    Returns
    -------
    TransformPlan
        A chain that applies the steps to the active selection in order.

    See Also
    --------
    TransformChain : Inspect ordering and cleanup of the resulting steps.

    Notes
    -----
    The plan retains the TransformChain execution order and has its own persistent
    signature name. Replaying a stored plan requires the same ordered transforms because
    frame changes generally do not commute.

    Examples
    --------
    >>> from pynbodyext.calculate import TransformPlan
    >>> from pynbodyext.transforms import ShiftPosTo, ShiftVelTo
    >>> plan = TransformPlan(ShiftPosTo("com"), name="centre")
    >>> both = plan.then(ShiftVelTo("com"))
    >>> assert len(plan.transforms) == 1 and len(both.transforms) == 2
    """

    signature_name = "pynbodyext.calculate.TransformPlan"


def chain_transforms(*transforms: TransformBase[Any]) -> TransformBase[Any]:
    """Return a transform chain from one or more transform calculators.

    Parameters
    ----------
    *transforms : TransformBase
        Operations to apply in the order supplied.

    Returns
    -------
    TransformChain
        Unevaluated transform sequence. Construction leaves coordinates intact.

    Raises
    ------
    ValueError
        If the sequence is empty.

    Notes
    -----
    Each transform sees the frame left by its predecessor. For instance, translating
    before rotating also rotates the displacement. The executed chain records a step per
    transform so reversible changes can be undone in reverse order.

    Examples
    --------
    >>> from pynbodyext.calculate.nodes.transforms import chain_transforms
    >>> from pynbodyext.transforms import ShiftPosTo, ShiftVelTo
    >>> import numpy as np
    >>> plan = chain_transforms(ShiftPosTo(np.zeros(3)), ShiftVelTo(np.zeros(3)))
    >>> assert len(plan.transforms) == 2
    """
    return TransformChain(*transforms)


# ``runtime.scopes`` builds a chain without importing this layer; see
# ``pynbodyext.calculate.interfaces``.
_register_builtin_factory("chain_transforms", chain_transforms)
