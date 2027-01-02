"""Evaluation engine for calculator graphs.

The engine is the runtime core of :mod:`pynbodyext.calculate`.  It owns
graph evaluation, dependency traversal, per-run cache interaction, trace and
performance recording, error collection, and result assembly.

Most users do not call :class:`EvalEngine` directly.  The normal entry point is
still ``calculator.run(sim)`` or ``calculator(sim)``.  Direct engine use is
mainly helpful for advanced integration, tests, and low-level debugging.

Normal Usage
------------
In everyday analysis code, you should usually let the calculator object invoke
the engine for you::

    result = calc.run(sim)
    print(result.value)

This keeps the call site compact and ensures default options attached to the
calculator are respected.

Direct Engine Usage
-------------------
Direct engine use is occasionally useful when writing framework-level tests or
embedding the execution model into a larger workflow::

    from pynbodyext.calculate import EvalEngine, PropertyBase


    class StellarMass(PropertyBase[float]):
        def instance_signature(self):
            return ("stellar_mass",)

        def calculate(self, sim):
            return float(sim["mass"].sum())


    engine = EvalEngine()
    result = engine.run(StellarMass(), sim)
    print(result.value)

Execution Model Overview
------------------------
A typical engine-managed run follows this sequence:

1. create a fresh :class:`ExecutionContext`
2. estimate graph size for progress reporting
3. evaluate the root node and its dependencies
4. reuse cached runtime values when available
5. store node summaries, reports, and diagnostics
6. assemble and return a :class:`Result`

Each node is evaluated in the same runtime context, which is why cache,
diagnostics, and provenance are coherent across the full graph.

"""

from __future__ import annotations

import time
import traceback
import uuid
import warnings
import weakref
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeVar, cast

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.diagnostics.observer import observation_phase, render_observer_report
from pynbodyext.calculate.result.enums import BuiltinKinds, CachePolicy, EffectPolicy, ErrorPolicy, NodeStatus
from pynbodyext.calculate.result.exceptions import CycleError
from pynbodyext.calculate.result.result import (
    ErrorInfo,
    NodeClassInfo,
    NodeRecord,
    ProvenanceInfo,
    Result,
    ResultNode,
    ValueSummary,
)
from pynbodyext.calculate.result.views import DiagnosticsView, ObservationsView, ReportsView
from pynbodyext.util._type import class_path

from ._engine_types import _EvaluationPlan, _MinimalBatchContext, _NodeExecutionState
from ._native_frame_observer import observe_native_frames
from ._record import ValueRecorder
from .context import ExecutionContext, _notify_end
from .input import NodeInput
from .options import RunOptions
from .persistence import try_capture_input
from .progress import NodeProgressEvent, RunProgressEvent
from .selection_observations import SelectionRecorder
from .sim_identity import (
    SimIdentityProvider,
    _effective_identity,
    _pinned_provider,
    id_based_sim_identity,
    is_stable_sim_identity,
)
from .transform_scope import PipelineTransformScope, freeze_array_views

if TYPE_CHECKING:
    from pynbodyext.calculate.interfaces import SavedInput
    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.store.base import ResultStore

TRaw = TypeVar("TRaw")
TPublic = TypeVar("TPublic")


def execute(
    calculator: CalculatorBase[TRaw, TPublic],
    sim: Any,
    options: RunOptions,
    *,
    provider: SimIdentityProvider | None = None,
    store: ResultStore | None = None,
    reuse: bool = True,
    _saved_input: SavedInput | None = None,
) -> Result[TPublic]:
    """Capture the input before execution and keep the facts needed for a deferred save."""
    catalogue = getattr(sim, "_halo_catalogue", None)
    catalogue_link = None if catalogue is None else (weakref.ref(catalogue), getattr(sim, "_halo_number", None))
    captured = _saved_input if _saved_input is not None else try_capture_input(sim, provider or id_based_sim_identity)
    engine = EvalEngine(sim_identity=provider) if provider is not None else EvalEngine()
    result = engine.run(calculator, sim, options, store=store, reuse=reuse, _saved_input=captured)
    result._save_catalogue = catalogue_link
    result._save_input = captured
    result._save_signature = result.provenance.calculator_signature_text if result.provenance is not None else None
    return result


class EvalEngine:
    """Evaluate calculator DAGs in a single run context.

    Parameters
    ----------
    sim_identity : SimIdentityProvider, optional
        Callable mapping a simulation object to the identity tuple used in
        provenance and in-run cache keys.  Defaults to :func:`id_based_sim_identity`,
        which assigns a lifetime token to each snapshot and view.

    Notes
    -----
    The engine checks an eligible result store before evaluating the graph when reuse is
    enabled. A fresh evaluation has its own execution context and dependency cache. The
    default identity here uses a process-local token, which cannot support
    cross-session lookup.

    Examples
    --------
    For a snapshot sim totalling 12 solar masses, bypass the per-run cache.

    >>> from pynbodyext.calculate import EvalEngine, RunOptions
    >>> from pynbodyext.properties import ParamSum
    >>> r = EvalEngine().run(ParamSum("mass"), sim, RunOptions(cache=False))
    >>> assert r.ok and r.value.in_units("Msol") == 12
    """

    def __init__(self, *, sim_identity: SimIdentityProvider = id_based_sim_identity) -> None:
        self._sim_identity = sim_identity

    def run(
        self,
        node: CalculatorBase[TRaw, TPublic],
        sim: Any,
        options: RunOptions | None = None,
        *,
        store: ResultStore | None = None,
        reuse: bool = True,
        _saved_input: SavedInput | None = None,
    ) -> Result[TPublic]:
        """Run ``node`` on ``sim`` and return a :class:`Result`.

        Parameters
        ----------
        node : CalculatorBase
            Root calculator node.
        sim : object
            Simulation object passed to the root calculator.
        options : RunOptions, optional
            Execution options.
        store : ResultStore, optional
            A result store keyed by ``(engine.make_sim_signature(sim), root
            CalculatorSignature)``.  With ``reuse`` (the default) a stored result
            is returned instead of computing (``result.from_store`` is true);
            otherwise the node is evaluated and the result is stored when the run
            completes cleanly (no errors), so a failed run never persists a
            partial value.  A persistent store is neither read nor written when
            either half of the key is session-only; the run warns and computes.
        reuse : bool, default True
            Look the result up unless the graph requires a write or explicit
            node records. A stored value cannot supply a live trace. ``False`` always
            recomputes, appends a new version and updates the current cache.
            Earlier versions remain available through their pinned references.

        Notes
        -----
        This is the hook that connects the result-store seam (see
        :mod:`pynbodyext.calculate.store`) into the real execution path: the
        simulation identity comes from the engine's pluggable ``sim_identity``
        provider, and the calculator identity is the content-addressed root
        signature.
        """
        opts = options or RunOptions()
        sim_signature = _saved_input.signature if _saved_input is not None else self.make_sim_signature(sim)
        # A user identity provider can run code before the first store lookup.
        graph = node._validate_recipe()

        store_refusal: str | None = None
        if store is not None:
            calculator_signature = node.to_signature()
            store_refusal = self._store_refusal(store, sim_signature, calculator_signature)
            if store_refusal is None and reuse and graph.can_reuse_result(opts.default_record_policy):
                hit = store.get(sim_signature=sim_signature, calculator_signature=calculator_signature, calculator=node)
                if hit is not None:
                    return hit

        started = time.perf_counter()

        ctx = ExecutionContext(
            sim=sim, sim_signature=sim_signature, run_id=str(uuid.uuid4()), options=opts, engine=self,
            uncached=graph.uncached,
        )

        if isinstance(sim, SimSnap):
            if _saved_input is None:
                _saved_input = try_capture_input(sim, _pinned_provider(sim, sim_signature, self._sim_identity))
            if _saved_input is not None:
                ctx.selection_recorder = SelectionRecorder(sim, _saved_input, ctx._node_stack)

        primary: BaseException | None = None
        run_label = node.log_label

        ctx._progress_sink.on_run_start(
            RunProgressEvent(
                run_id=ctx.run_id, root_name=run_label, started_at=started, total_nodes=graph.count
            )
        )
        ctx.log("debug", f"run start: {run_label}")

        # A successful bare transform transfers its active handle to the caller.
        # Until delivery, a failed wrapper, observer or store still owes cleanup.
        handoff = PipelineTransformScope(restore=True) if node.kind == BuiltinKinds.TRANSFORM else None
        with handoff.lifetime(ctx, node) if handoff is not None else nullcontext():
            try:
                with (
                    observe_native_frames(ctx.selection_recorder)
                    if ctx.selection_recorder is not None
                    else nullcontext()
                ):
                    root = self.evaluate(node, ctx, NodeInput(sim_raw=sim, sim_current=sim, transform_owner=handoff))
            except BaseException as exc:
                primary = exc
                if (
                    not isinstance(exc, Exception)
                    or opts.errors == ErrorPolicy.RAISE
                    or ctx.nodes.last_error_id is None
                ):
                    raise
                if handoff is not None:
                    handoff.finish_delivery(ctx, node, exc)
                root = ctx.nodes.registry[ctx.nodes.last_error_id]
            finally:
                status = "error" if primary is not None else "ok"
                finished_for_event = time.perf_counter()
                _notify_end(
                    primary,
                    ctx._progress_sink.on_run_end,
                    RunProgressEvent(
                        run_id=ctx.run_id,
                        root_name=run_label,
                        status=status,
                        started_at=started,
                        finished_at=finished_for_event,
                        elapsed_s=finished_for_event - started,
                        total_nodes=graph.count,
                        node_count=len(ctx.nodes.registry),
                        warning_count=len(ctx.records.warnings),
                        error_count=len(ctx.records.errors),
                    ),
                )
                ctx.log("debug", f"run end: {run_label} status={status}")

            # Both the calculation and progress callbacks can mutate signed parameters.
            if store is not None or (opts.progress is not None and not isinstance(opts.progress, (bool, str))):
                node._validate_recipe()
            result = self._assemble_result(node=node, ctx=ctx, root=root, run_label=run_label, started=started)

            if store is not None and root.status == NodeStatus.OK and not result.errors:
                if store_refusal is None:
                    result.store_ref = store.store(
                        result, sim_signature=ctx.sim_signature, calculator_signature=calculator_signature
                    )
                else:
                    # The run itself succeeded; only its key would be meaningless in a
                    # later session, so the result is returned but not persisted.
                    warnings.warn(f"result of {run_label!r} was not stored: {store_refusal}", UserWarning, stacklevel=2)

            if handoff is not None and primary is None:
                handoff.finish_delivery(ctx, node, None)
            return result

    @staticmethod
    def _store_refusal(store: ResultStore, sim_signature: tuple[Any, ...], calculator_signature: Any) -> str | None:
        """Why *store* cannot key this run, or ``None`` when it can.

        Only a persistent store refuses: its keys must mean the same thing in the
        next session, so neither half may be session-only.
        """
        if not getattr(store, "persistent", True):
            return None
        if not is_stable_sim_identity(sim_signature):
            return (
                f"the simulation identity {sim_signature!r} is session-only (a snapshot without a file, "
                "a partial load without a logical loader, or an externally transformed snapshot)"
            )
        if not calculator_signature.stable:
            paths = ", ".join(calculator_signature.unstable_paths) or "unknown"
            return f"its signature is session-specific at {paths}"
        return None

    # ------------------------------------------------------------------
    # Batch / light-weight execution path
    # ------------------------------------------------------------------

    def run_light(
        self,
        node: CalculatorBase[TRaw, TPublic],
        sim: Any,
        options: RunOptions,
        *,
        _precomputed_node_sig: tuple[Any, ...] | None = None,
        _pipeline_parent: ExecutionContext | None = None,
        _isolated: bool = False,
    ) -> TPublic:
        """Run *node* on *sim* and return only the public value, with minimal overhead.

        Compared with :meth:`run`, this method:

        - uses an empty ``sim_signature`` and ``run_id`` to avoid ``uuid.uuid4()``
          and ``make_sim_signature`` overhead,
        - skips ``on_run_start`` and ``on_run_end``,
        - passes the batch's precomputed node signature to :meth:`_evaluate_light` when available,
        - skips ``_assemble_result`` and all report/diagnostics collection.

        For nodes with **no** child :class:`CalculatorBase` dependencies
        (no nested calculators in ``Param`` fields, no filter/transform wrappers),
        dispatches to :meth:`_run_minimal` which avoids creating
        :class:`ExecutionContext`, :class:`ResultNode`, and all collector
        objects entirely.

        Intended for tight loops (e.g. per-bin evaluation) where the same node
        is applied to many sub-snapshots.  Use :meth:`CalculatorBase.batch` to
        obtain a caller that pre-computes the node signature once.
        """
        graph = node._validate_recipe()
        # A leaf without transforms, filters or child calculators cannot
        # acquire a managed transform. Preserve the minimal path for it.
        if _pipeline_parent is None and not graph.has_children and node.effect != EffectPolicy.MUTATING:
            return self._run_minimal(node, sim, options)

        # Full light path: nested-calculator Param deps, etc.
        ctx = ExecutionContext(
            sim=sim, sim_signature=(), run_id="", options=options, engine=self, uncached=graph.uncached
        )
        work = NodeInput(sim_raw=sim, sim_current=sim)
        if _pipeline_parent is not None:
            _pipeline_parent._require_valid_frame()
            ctx.mutation = _pipeline_parent.mutation
        # A live grid can outlast the context that produced it. Each
        # subcalculation still borrows a frame and must return it intact.
        if _isolated or _pipeline_parent is not None:
            work = replace(work, pipeline_managed=True, transform_owner=PipelineTransformScope(restore=True))
        elif node.kind == BuiltinKinds.TRANSFORM:
            work = replace(work, transform_owner=PipelineTransformScope(restore=True))
        try:
            node_sig = node.signature() if _precomputed_node_sig is None else _precomputed_node_sig
            return self._evaluate_light(node, ctx, work, node_sig=node_sig)
        except Exception:
            if _pipeline_parent is not None and ctx.pipeline_frame_failed:
                _pipeline_parent.pipeline_frame_failed = True
                raise
            if options.errors == ErrorPolicy.RAISE:
                raise
            return None  # type: ignore[return-value]

    def _run_minimal(self, node: CalculatorBase[TRaw, TPublic], sim: Any, options: RunOptions) -> TPublic:
        """Absolute minimal execution path for nodes with no child CalculatorBase dependencies.

        Uses :class:`_MinimalBatchContext` instead of :class:`ExecutionContext` to avoid
        allocating :class:`RuntimeCache`, :class:`TraceCollector`, :class:`PerfCollector`,
        :class:`ResultNode`, ``log_events``, ``node_registry``, and ``runtime_store``
        on every invocation.

        Only called by :meth:`run_light` when ``node.dependencies()`` is empty.
        """
        ctx = _MinimalBatchContext(sim, options, self)
        work = NodeInput(sim_raw=sim, sim_current=sim)
        try:
            self._check_node_input(node, work)
            raw = node.execute(ctx, work)  # type: ignore[arg-type]
            raw = node.materialize(ctx, raw)  # type: ignore[arg-type]
            public = node.public_value(raw)
            return node.materialize_public(ctx, public)  # type: ignore[arg-type]
        except Exception:
            if options.errors == ErrorPolicy.RAISE:
                raise
            return None  # type: ignore[return-value]

    def _evaluate_light(
        self, node: CalculatorBase[TRaw, TPublic], ctx: ExecutionContext, work: NodeInput, *, node_sig: tuple[Any, ...]
    ) -> TPublic:
        """Only descendants of this fresh root need cache entries and progress events."""
        result = self._create_node_result(node, ctx, node_sig)
        state = _NodeExecutionState()
        ctx._evaluation_stack.append((id(node), work.cache_token))
        ctx._node_stack.append(result)
        try:
            # Release the borrowed bin frame while its node is still active.
            owner = work.transform_owner
            with owner.lifetime(ctx, node) if owner is not None else nullcontext():
                self._execute_scoped_node(node, ctx, work, state)
                if owner is not None and not work.pipeline_managed:
                    owner.finish_delivery(ctx, node, None)
            result.status = NodeStatus.OK
            return state.public_value
        finally:
            ctx._node_stack.pop()
            ctx._evaluation_stack.pop()

    @staticmethod
    def _check_node_input(node: CalculatorBase[Any, Any], work: NodeInput) -> Any:
        """Let a node look over the particles it is about to be computed from.

        This lives here, where every node's ``execute`` is called, rather than on a
        base class: :meth:`CalculatorBase.execute` is abstract and every concrete
        node overrides it — including ones that never go through
        :class:`RuntimeCalculatorBase` (``Pipeline``, ``CombinedCalculator``, the
        bin nodes) — so an implementation there would cover one branch of the class
        tree instead of all of it.  See :meth:`CalculatorBase.check_input` for what
        the default does.
        """
        sim = work.active_sim
        node.check_input(sim)
        return sim

    def _apply_node_scope(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, work: NodeInput, lifetime: ExitStack
    ) -> NodeInput:
        """Apply ``node.scope`` (transforms then filter) to ``work`` before execution.

        Scoped composition is expressed by cloning the concrete calculator with a
        non-empty :class:`~.runtime.scopes.ScopeSpec`; the engine applies that scope
        right before running ``node.execute`` so the same filtering/transform logic
        works for every calculator type without a wrapper node.
        """
        scope = getattr(node, "scope", None)
        if scope is None or scope.is_empty:
            return work
        transform = scope.as_transform()
        if transform is not None:
            from pynbodyext.calculate.runtime.input import TransformResult

            with ctx.phase(node, "transform"):
                if scope.should_revert and transform._requires_frame():
                    owner = PipelineTransformScope(restore=True)
                    lifetime.enter_context(owner.lifetime(ctx, node))
                    work = replace(work, pipeline_managed=True, transform_owner=owner)
                    target = work
                else:
                    # Retained standalone transforms preserve their target and live views.
                    target = replace(work, transform_owner=PipelineTransformScope(restore=False))
                edge = ("scope", "transforms", "0") if len(scope.transforms) == 1 else ("scope",)
                transform_result = ctx.raw_value(transform, target, edge=edge)
                if not isinstance(transform_result, TransformResult):
                    raise TypeError("transform nodes must return TransformResult")
                work = work.with_transform(transform_result)

        if scope.filter is not None:
            with ctx.phase(node, "filter"):
                work = ctx.select(scope.filter, work, role="output_filter", edge=("scope", "filter"))

        return work

    def _execute_scoped_node(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, work: NodeInput, state: _NodeExecutionState
    ) -> None:
        if node._manages_output_scopes and not work.pipeline_managed:
            work = replace(work, pipeline_managed=True)
        with ExitStack() as lifetime:
            work = self._apply_node_scope(node, ctx, work, lifetime)
            # A group such as shift & measurement borrows a frame until the
            # entire group has a value. Its parent must see the original frame.
            if not node._manages_output_scopes and node._owns_transform_inputs():
                owner = PipelineTransformScope(restore=True)
                lifetime.enter_context(owner.lifetime(ctx, node))
                work = replace(work, pipeline_managed=True, transform_owner=owner)
            checked_sim = self._check_node_input(node, work)
            if ctx.selection_recorder is not None and ctx.current_node is not None:
                ctx.selection_recorder.measurements[ctx.current_node.node_id] = ctx.selection_recorder.context(
                    checked_sim
                )
            state.raw_value = node._execute_in_scope(ctx, work)
            ctx._require_valid_frame()
            if ctx.selection_recorder is not None and ctx.current_node is not None:
                from .input import FilterResult

                ctx.selection_recorder.measured_units(ctx.current_node.node_id, checked_sim)
                if isinstance(state.raw_value, FilterResult):
                    ctx.selection_recorder.register_filter(
                        ctx.current_node.node_id, work.selection_binding, state.raw_value
                    )
            with observation_phase("materialize"):
                state.raw_value = node.materialize(ctx, state.raw_value)
                state.public_value = node.materialize_public(ctx, node.public_value(state.raw_value))
                if work.pipeline_managed:
                    public = freeze_array_views(state.public_value)
                    state.raw_value = (
                        public if state.raw_value is state.public_value else freeze_array_views(state.raw_value)
                    )
                    state.public_value = public
        ctx._require_valid_frame()

    # ------------------------------------------------------------------

    def evaluate(
        self, node: CalculatorBase[TRaw, TPublic], ctx: ExecutionContext, input: NodeInput | None = None
    ) -> ResultNode:
        """Evaluate one node within an existing :class:`ExecutionContext`."""
        ctx._require_valid_frame()
        plan = self._make_evaluation_plan(node, ctx, input)
        if plan.stack_key in ctx._evaluation_stack:
            raise CycleError(f"Cycle detected while evaluating {node.log_label!r}")

        cached_node = self._try_cache_hit(node, ctx, plan)
        if cached_node is not None:
            return cached_node

        structured_signature = plan.structured_signature
        node_result = self._create_node_result(
            node, ctx, structured_signature.cache_key(), structured_signature.payload
        )
        if ctx.selection_recorder is not None:
            ctx.selection_recorder.register(node, node_result.node_id, structured_signature, plan.work.sim_current)
        is_root = ctx.current_node is None
        if is_root:
            ctx.nodes.root_signature = structured_signature

        ctx._evaluation_stack.append(plan.stack_key)
        state = _NodeExecutionState()
        try:
            with ctx.node_scope(node_result, node), ctx.observe_node_access(node_result, node):
                self._execute_scoped_node(node, ctx, plan.work, state)
            return self._finalize_successful_node(
                node=node, ctx=ctx, node_result=node_result, state=state, plan=plan, is_root=is_root
            )
        except Exception as exc:
            self._record_node_error(
                ctx=ctx,
                node_result=node_result,
                exc=exc,
                raw_value=state.raw_value,
                public_value=state.public_value,
                is_root=is_root,
            )
            raise
        finally:
            ctx._evaluation_stack.pop()
            if node.effect == EffectPolicy.MUTATING and node.kind != BuiltinKinds.TRANSFORM:
                # Extension writes can bypass observed field access or fail after a partial update.
                ctx.mutation.unknown_generation = ctx.advance_mutation_generation("declared write")

    def _make_evaluation_plan(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, input: NodeInput | None
    ) -> _EvaluationPlan:
        work = input or NodeInput(sim_raw=ctx.sim, sim_current=ctx.sim)
        work = work.with_mutation_generation(ctx.mutation.generation)

        cache_policy = getattr(node, "cache_policy", CachePolicy.AUTO)
        cacheable = (
            node.cacheable and cache_policy != CachePolicy.NONE
            and node.effect != EffectPolicy.MUTATING and id(node) not in ctx.uncached
        )
        compiled_signature = node.to_signature()
        observe = ctx.options.observe
        stack_scope: tuple[Any, ...] = work.observed_scope_cache_token if observe else work.cache_token
        # The context owns its root. Temporary views may die between two requests.
        if work.sim_current is not ctx.sim:
            stack_scope += (id_based_sim_identity(work.sim_current),)
        cache_key: tuple[Any, ...] = (
            ctx.sim_signature,
            stack_scope,
            compiled_signature.cache_key(),
            work.pipeline_managed,
            # Sharing a ResultNode also shares its name and retained values.
            node.name,
            node.record_policy or ctx.options.default_record_policy,
        )
        if observe:
            # Applying or reverting a native transform changes the frame for derived fields too.
            cache_key += (ctx.mutation.pipeline_generation,)

        return _EvaluationPlan(
            work=work,
            stack_key=(id(node), stack_scope),
            cache_key=cache_key,
            observe=observe,
            cacheable=cacheable,
            errors_at_entry=len(ctx.records.errors),
            cache_policy=cache_policy,
            structured_signature=compiled_signature,
        )

    def _semantic_calculator_class_path(self, payload: Any) -> str | None:
        while isinstance(payload, dict):
            declared = payload.get("class")
            if isinstance(declared, str):
                return declared

            if payload.get("node") != "calculator_value_property":
                break
            payload = payload.get("calculator")
        return None

    def _try_cache_hit(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, plan: _EvaluationPlan
    ) -> ResultNode | None:
        cached_runtime = None
        if plan.cacheable:
            if plan.observe:
                cached_runtime = ctx.cache.get_compatible(plan.cache_key, ctx.observed_cache_token_is_current)
            else:
                cached_runtime = ctx.cache.get(plan.cache_key)
        if cached_runtime is None:
            ctx.trace.cache(
                node_id="pending",
                node_name=node.log_label,
                event="miss" if plan.cacheable else "skip",
                key=repr(plan.cache_key),
            )
            return None

        cached_node = ctx.nodes.registry[cached_runtime.node_id]
        ctx._link_parent(cached_node)
        node_name = cached_node.label or node.log_label
        ctx.trace.cache(node_id=cached_node.node_id, node_name=node_name, event="hit", key=repr(plan.cache_key))
        ctx.log("debug", f"cache hit: {node_name}", node_id=cached_node.node_id)

        now = time.perf_counter()
        ctx._progress_sink.on_node_end(
            NodeProgressEvent(
                run_id=ctx.run_id,
                node_id=cached_node.node_id,
                node_name=node_name,
                kind=str(cached_node.kind),
                depth=len(ctx._node_stack),
                status="ok",
                started_at=now,
                finished_at=now,
                elapsed_s=0.0,
                from_cache=True,
            )
        )
        return cached_node

    def _create_node_result(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, signature: tuple[Any, ...], payload: Any = None
    ) -> ResultNode:
        result = ResultNode(
            node_id=ctx.new_node_id(),
            kind=node.kind,
            signature=signature,
            name=node.name,
            display_name=node.log_label,
            class_info=NodeClassInfo(
                calculator_type=node.__class__.__name__,
                calculator_class_path=class_path(node),
                semantic_calculator_class_path=self._semantic_calculator_class_path(payload),
            ),
            record=NodeRecord(policy=node.record_policy or ctx.options.default_record_policy),
        )

        ctx.register_node(result)
        return result

    def _record_node_error(
        self,
        *,
        ctx: ExecutionContext,
        node_result: ResultNode,
        exc: Exception,
        raw_value: Any,
        public_value: Any,
        is_root: bool,
    ) -> None:
        node_result.status = NodeStatus.ERROR
        phase = node_result.run.phases[-1].phase if node_result.run.phases else None
        node_result.run.error = ErrorInfo(
            error_type=exc.__class__.__name__,
            message=str(exc),
            phase=phase,
            traceback_text="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
        )
        # Enrich the propagated exception (RAISE path) with node/phase context so the
        # traceback alone tells the user where it failed.  ``add_note`` is 3.11+.
        if hasattr(exc, "add_note"):
            location = f"{node_result.display_name} in phase {phase!r}" if phase else node_result.display_name
            exc.add_note(f"pynbodyext.calculate: {location} failed")
        ctx.nodes.last_error_id = node_result.node_id
        ctx.records.errors.append(node_result.run.error)

        summary_source = public_value if public_value is not None else raw_value
        if summary_source is not None:
            # A broken summary may be the original failure. Keep that exception.
            try:
                node_result.record.value_summary = self.summarize_value(summary_source)
            except Exception:
                node_result.record.value_summary = None

        ValueRecorder.store_recorded_values(
            node_result, raw_value=raw_value, public_value=public_value, is_root=is_root, had_error=True
        )

    def _finalize_successful_node(
        self,
        *,
        node: CalculatorBase[Any, Any],
        ctx: ExecutionContext,
        node_result: ResultNode,
        state: _NodeExecutionState,
        plan: _EvaluationPlan,
        is_root: bool,
    ) -> ResultNode:
        node_result.record.value_summary = self.summarize_value(state.public_value)
        observed_fields = ctx.observed_cache_fields(node_result) if plan.observe else frozenset()
        if plan.observe:
            # Uncached children still contribute to their parents' invalidation.
            node_result.run.artifacts["observed_cache_fields"] = tuple(sorted(observed_fields))

        frame_changed = ctx.mutation.pipeline_generation > plan.work.mutation_generation
        cache_result = (
            ctx.cache.enabled
            and plan.cacheable
            and len(ctx.records.errors) == plan.errors_at_entry
            and not frame_changed
            and ValueRecorder.should_store_runtime_cache(
                node, state.raw_value, state.public_value, plan.cache_policy, ctx.options
            )
        )
        cache_key = plan.cache_key
        if cache_result and plan.observe:
            observed_token = ctx.observed_cache_token(observed_fields)
            node_result.run.artifacts["observed_cache_token"] = observed_token
            cache_key = (*cache_key, observed_token)

        ValueRecorder.store_recorded_values(
            node_result=node_result,
            raw_value=state.raw_value,
            public_value=state.public_value,
            is_root=is_root,
            had_error=False,
            auto_record_public_value=cache_result
            and ValueRecorder.should_auto_record_public_value(
                public_value=state.public_value, record_policy=node_result.record.policy, options=ctx.options
            ),
        )
        # Summaries and retention checks may fail on user-defined values.
        ctx.register_runtime_value(node_result.node_id, state.raw_value, state.public_value)
        if cache_result:
            ctx.cache.set(cache_key, ctx.nodes.runtime[node_result.node_id], index_compatible=plan.observe)
        node_result.status = NodeStatus.OK
        return node_result

    def _build_provenance(
        self, node: CalculatorBase[Any, Any], ctx: ExecutionContext, started: float, finished: float
    ) -> ProvenanceInfo:
        root_signature = ctx.nodes.root_signature or node.to_signature()
        return ProvenanceInfo(
            calculator_signature=root_signature.cache_key(),
            calculator_signature_text=root_signature.to_json(),
            calculator_signature_hash=root_signature.hash,
            execution_limits=tuple(
                entry
                for producer in ctx.nodes.registry.values()
                for entry in producer.run.artifacts.get("execution_limits", ())
            ),
            sim_signature=ctx.sim_signature,
            started_at=started,
            finished_at=finished,
        )

    def _collect_reports(self, ctx: ExecutionContext, root: ResultNode, run_label: str) -> dict[str, str]:
        return {
            "perf": ctx.perf.report_text(ctx.nodes.registry, title=run_label),
            "cache": ctx.cache.report_text(),
            "observer": render_observer_report(ctx.records.access_observations.values()),
            "trace_timeline": ctx.trace.render_timeline(),
            "trace_tree": ctx.trace.render_tree(ctx.nodes.registry, root.node_id),
        }

    def _collect_diagnostics(self, ctx: ExecutionContext, named: dict[str, ResultNode]) -> dict[str, Any]:
        named_values = {
            name: ctx.nodes.runtime[node_result.node_id].public_value
            for name, node_result in named.items()
            if node_result.node_id in ctx.nodes.runtime
        }
        return {
            "trace_events": list(ctx.trace.events),
            "cache_events": list(ctx.cache.events),
            "observations": {
                node_id: observation.as_dict() for node_id, observation in ctx.records.access_observations.items()
            },
            "observer_events": [
                event.as_dict()
                for observation in ctx.records.access_observations.values()
                for event in observation.events
            ],
            "log_events": list(ctx.records.log_events),
            "named_values": named_values,
        }

    def _assemble_result(
        self,
        *,
        node: CalculatorBase[TRaw, TPublic],
        ctx: ExecutionContext,
        root: ResultNode,
        run_label: str,
        started: float,
    ) -> Result[TPublic]:
        finished = time.perf_counter()

        provenance = self._build_provenance(node, ctx, started, finished)

        named = {
            name: ctx.nodes.registry[node_id]
            for name, node_id in ctx.nodes.named.items()
            if node_id in ctx.nodes.registry
        }

        reports = self._collect_reports(ctx, root, run_label)
        diagnostics = self._collect_diagnostics(ctx, named)

        perf_summary = ctx.perf.summary(ctx.nodes.registry, cache_hit_count=ctx.cache.hit_count)
        cache_summary = ctx.cache.summary()
        perf_summary.cache_miss_count = int(cache_summary["misses"])
        perf_summary.cache_store_count = int(cache_summary["stores"])

        root_value = cast(
            "TPublic", ctx.nodes.runtime[root.node_id].public_value if root.node_id in ctx.nodes.runtime else None
        )

        result = Result(
            value=root_value,
            _execution_input=ctx.sim_signature,
            root=root,
            nodes=dict(ctx.nodes.registry),
            named=named,
            calculator=node,
            observations=ObservationsView(dict(ctx.records.access_observations)),
            provenance=provenance,
            perf_summary=perf_summary,
            warnings=list(ctx.records.warnings),
            errors=list(ctx.records.errors),
            selection_observations=ctx.selection_recorder.finish(root.node_id, ctx.nodes.registry)
            if ctx.selection_recorder
            else None,
            reports=ReportsView(reports),
            diagnostics=DiagnosticsView(diagnostics),
        )
        execution_tree_report = result.execution_tree

        root.run.artifacts.update(reports)
        root.run.artifacts["execution_tree_report"] = execution_tree_report
        root.run.artifacts["log_events"] = list(ctx.records.log_events)
        result.reports["execution_tree"] = execution_tree_report

        return result

    def summarize_value(self, value: Any) -> ValueSummary | None:
        """Create a compact summary used in reports and result nodes."""
        return ValueRecorder.summarize_value(value)

    def make_sim_signature(self, sim: Any) -> tuple[Any, ...]:
        """Return the simulation identity fragment used in cache keys and provenance."""
        return _effective_identity(sim, self._sim_identity)
