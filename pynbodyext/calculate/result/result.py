"""Result objects and reporting surface for calculator execution.

Every calculator run returns a :class:`Result`. A result stores the public root
value together with node-level execution records, named outputs, summaries,
reports, and raw diagnostics.

Most users interact with this module after execution has finished.

What A Result Contains
----------------------
A :class:`Result` exposes several layers of output:

- ``value``: public root value
- ``root``: root :class:`ResultNode`
- ``nodes``: all recorded nodes keyed by node id
- ``named``: nodes registered by ``named()``, ``keep()``, or pipeline outputs
- ``perf_summary``: aggregate runtime counters
- ``reports``: formatted trace/cache/performance reports
- ``diagnostics``: raw event payloads
- ``observations``: per-node pynbody field read/dirty/delete observations

Common Usage
------------
Typical post-run inspection::

    result = calc.run(sim, progress="phase")
    print(result.value)
    print(result.get("mass"))
    print(result.perf_summary)
    print(result.reports["trace_tree"])

ResultNode
----------
Each :class:`ResultNode` stores one node's execution outcome, including status,
value summaries, phase records, children, and optional error information.

This is useful when debugging graph-level behavior or partial failures under
collect-style error policies.

Reports Versus Diagnostics
--------------------------
Use ``result.reports`` for human-readable summaries.

Use ``result.diagnostics`` for raw machine-friendly event streams, such as:

- trace events
- cache events
- emitted logs
- observed pynbody field access events

When To Read This Module Directly
---------------------------------
This module matters most when you are:

- debugging a new calculator class
- inspecting why a node recomputed or reused cache
- analyzing partial failures in pipelines
- building custom notebook or reporting helpers on top of run outputs

Notes
-----
If you care about execution provenance, trace order, or cache behavior, prefer
``result = calc.run(sim)`` over extracting only the scalar value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Generic, TypeGuard, TypeVar

from pynbodyext.calculate.diagnostics.observer import (
    AccessObservation,
    format_observation_access,
    render_observer_report,
)
from pynbodyext.calculate.diagnostics.perf import PerfSummary, PhaseRecord
from pynbodyext.calculate.display import Block, Card, InfoView, Pre, TextReport, compact_repr, format_time
from pynbodyext.util._type import register_annotation_names

from .enums import NodeKind, NodeStatus, RecordPolicy
from .views import (
    DiagnosticsView,
    ErrorListView,
    NamedValuesView,
    NamedView,
    ObservationsView,
    ReportsView,
    WarningListView,
    as_view,
)

if TYPE_CHECKING:
    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.runtime.selection_observations import SelectionObservations
    from pynbodyext.calculate.store.base import RecordRef

T = TypeVar("T")


@dataclass(slots=True, repr=False)
class ValueSummary(InfoView):
    """Compact description of a runtime value."""

    python_type: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    units: str | None = None
    preview: str | None = None

    def _display_rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = [("type", self.python_type)]
        if self.shape is not None:
            rows.append(("shape", self.shape))
        if self.dtype is not None:
            rows.append(("dtype", self.dtype))
        if self.units is not None:
            rows.append(("units", self.units))
        if self.preview is not None:
            rows.append(("preview", compact_repr(self.preview, max_length=160)))
        return rows


@dataclass(slots=True, repr=False)
class ErrorInfo(InfoView):
    """Structured error information captured during evaluation."""

    error_type: str
    message: str
    phase: str | None = None
    traceback_text: str | None = None

    def _display_rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = [("type", self.error_type), ("message", self.message)]
        if self.phase is not None:
            rows.append(("phase", self.phase))
        return rows

    def _display_blocks(self) -> list[Block]:
        return [Pre(self.traceback_text)] if self.traceback_text else []


@dataclass(slots=True)
class NodeClassInfo:
    """Calculator class identity recorded for a node (for reporting/grouping)."""

    calculator_type: str | None = None
    calculator_class_path: str | None = None
    semantic_calculator_class_path: str | None = None


@dataclass(slots=True)
class NodeRecord:
    """The value a node retains, per its recording policy."""

    policy: RecordPolicy | None = None
    raw_value: Any = None
    value: Any = None
    value_summary: ValueSummary | None = None
    stored_raw: bool = False
    stored_value: bool = False


@dataclass(slots=True)
class NodeRunState:
    """Execution bookkeeping captured while a node ran."""

    phases: list[PhaseRecord] = field(default_factory=list)
    artifacts: dict[str, Any] = field(default_factory=dict)
    observation: AccessObservation | None = None
    error: ErrorInfo | None = None


@dataclass(slots=True)
class ResultNode:
    """Execution record for one evaluated calculator node."""

    node_id: str
    kind: NodeKind
    signature: tuple[Any, ...]
    status: NodeStatus = NodeStatus.PENDING
    name: str | None = None
    display_name: str | None = None

    class_info: NodeClassInfo = field(default_factory=NodeClassInfo)
    record: NodeRecord = field(default_factory=NodeRecord)
    run: NodeRunState = field(default_factory=NodeRunState)

    parent_ids: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        """Return a human-readable label for reports and display."""
        return self.display_name or self.name or str(self.kind)

    @property
    def ref(self) -> str:
        return f"n{self.node_id.rsplit(':', 1)[-1]}"

    def __repr__(self) -> str:
        from .repr import ResultRepr

        return ResultRepr.result_node_repr(self)

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        printer.text("ResultNode(...)" if cycle else repr(self))

    def _repr_card(self) -> Card:
        from .repr import ResultRepr

        return ResultRepr.result_node_card(self)

    def _repr_html_(self) -> str:
        return self._repr_card().html()

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return self._repr_card().mimebundle(repr(self))


@dataclass(slots=True, repr=False)
class ProvenanceInfo(InfoView):
    """Provenance metadata describing the calculator and simulation input.

    Renders the same rows in every display style, so typing ``result.provenance``
    in a notebook shows the calculator hash / simulation identity / wall time
    exactly as the ``Result`` card does — in the ``rich`` card, the ``simple``
    ``<table>`` or the plain-text summary.
    """

    calculator_signature: tuple[Any, ...]
    sim_signature: tuple[Any, ...]
    started_at: float
    finished_at: float | None = None
    calculator_signature_text: str | None = None
    calculator_signature_hash: str | None = None

    def _display_title(self) -> str:
        return "Provenance"

    def _display_rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = []
        if self.calculator_signature_hash is not None:
            rows.append(("calculator hash", self.calculator_signature_hash))
        elif self.calculator_signature_text is not None:
            rows.append(("calculator", compact_repr(self.calculator_signature_text, max_length=180)))
        rows.append(("sim signature", compact_repr(self.sim_signature, max_length=180)))
        if self.finished_at is not None:
            rows.append(("wall time", format_time(self.finished_at - self.started_at)))
        return rows


@dataclass(slots=True)
class Result(Generic[T]):
    """Public result returned by :meth:`CalculatorBase.run`.

    Parameters
    ----------
    value : object
        Public value of the root calculator.
    root : ResultNode
        Execution record for the root node.
    nodes : dict
        All nodes evaluated during the run, keyed by node id.
    named : dict, optional
        Named nodes registered by ``keep()``, ``named()``, or pipeline outputs.

    Notes
    -----
    Node ids are available for debugging but are hidden from user-facing reports
    unless ``show_ids=True`` is requested.
    """

    value: T
    root: ResultNode
    nodes: dict[str, ResultNode]
    named: dict[str, ResultNode] | NamedView = field(default_factory=NamedView)
    #: The live calculator that produced this result, when known.  Set by the
    #: engine to the root node on a live run, and reconstructed from the stored
    #: ``provenance.calculator_signature_text`` for a result loaded from a store.
    #: Excluded from equality/repr so it does not change result identity.
    calculator: CalculatorBase | None = field(default=None, compare=False, repr=False)
    observations: ObservationsView = field(default_factory=ObservationsView)
    provenance: ProvenanceInfo | None = None
    perf_summary: PerfSummary = field(default_factory=PerfSummary)
    warnings: list[str] | WarningListView = field(default_factory=WarningListView)
    errors: list[ErrorInfo] | ErrorListView = field(default_factory=ErrorListView)

    reports: ReportsView = field(default_factory=ReportsView)
    diagnostics: DiagnosticsView = field(default_factory=DiagnosticsView)
    #: True when the result was read from a result store instead of computed.
    from_store: bool = field(default=False, compare=False)
    #: Exact saved/reused version, scoped to the run's store; None without persistence.
    store_ref: RecordRef | None = field(default=None, compare=False, repr=False)

    _save_catalogue: Any = field(default=None, compare=False, repr=False)
    #: Filter memberships and measurement frames captured by this execution.
    #: A value loaded from a ResultStore carries ``None``. A Database archives
    #: confirmed observations by version for lookup through ``db.results.where(...)``.
    selection_observations: SelectionObservations | None = field(default=None, compare=False, repr=False)
    _save_input: Any = field(default=None, compare=False, repr=False)
    _save_source: Any = field(default=None, compare=False, repr=False)
    _save_signature: str | None = field(default=None, compare=False, repr=False)
    _database: Any = field(default=None, compare=False, repr=False)

    def save(self, database: Any = None, *, name: str | None = None) -> RecordRef:
        """Save this result to an explicit, context-local or bound database.

        Each successful save creates a new immutable version. The return value
        is its pinned RecordRef; no destination is invented when none is set.
        """
        from pynbodyext.calculate.interfaces import DATABASE_CONTEXT

        context = DATABASE_CONTEXT.get()
        target = database if database is not None else (context[0] if context else self._database)
        if target is None:
            raise ValueError("specify a database with result.save(db) or db.use()")
        return target.save_result(self, name=name)

    def __post_init__(self) -> None:
        self.named = as_view(self.named, NamedView)
        self.errors = as_view(self.errors, ErrorListView)
        self.warnings = as_view(self.warnings, WarningListView)
        self.reports = as_view(self.reports, ReportsView)
        self.diagnostics = as_view(self.diagnostics, DiagnosticsView)
        self.observations = as_view(self.observations, ObservationsView)
        # dataclasses.replace can pass a view still bound to the original graph.
        if self.observations._owner is not None:
            self.observations = ObservationsView(self.observations)
        self.observations._owner = self

    def __repr__(self) -> str:
        from .repr import ResultRepr

        return ResultRepr.result_repr(self)

    def _repr_pretty_(self, printer: Any, cycle: bool) -> None:
        printer.text("Result(...)" if cycle else repr(self))

    def _repr_card(self) -> Card:
        from .repr import ResultRepr

        return ResultRepr.result_card(self)

    def _repr_html_(self) -> str:
        return self._repr_card().html()

    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> dict[str, str]:
        return self._repr_card().mimebundle(repr(self))

    @property
    def ok(self) -> bool:
        """Whether the run completed without collected errors."""
        return not self.has_errors()

    @property
    def node_count(self) -> int:
        """Number of result nodes evaluated during the run."""
        return len(self.nodes)

    @property
    def named_values(self) -> NamedValuesView:
        """Public values for named nodes that were materialized.

        Renders as the ``Named values`` section of the result card.
        """
        return NamedValuesView(self.diagnostics.get("named_values", {}))

    @property
    def execution_tree(self) -> TextReport:
        """The execution tree, annotated with runtime diagnostics.

        Renders as the ``Execution tree`` section of the result card.  For a
        truncated or id-annotated tree, use
        :meth:`pynbodyext.calculate.result.query.ResultQuery.execution_tree`.
        """
        from .query import ResultQuery

        return TextReport("Execution tree", ResultQuery.execution_tree(self))

    @property
    def performance(self) -> TextReport:
        """The formatted performance report (the card's ``Performance`` section)."""
        from .repr import ResultRepr

        return TextReport("Performance", ResultRepr.perf_table(self))

    @property
    def cache(self) -> TextReport:
        """The runtime cache report (the card's ``Cache`` section)."""
        from .repr import ResultRepr

        return TextReport("Runtime Cache", ResultRepr.cache_section(self))

    def get_node(self, node_id: str) -> ResultNode:
        """Return a result node by internal node id."""
        return self.nodes[node_id]

    def get_named(self, name: str) -> ResultNode:
        """Return a result node by registered name."""
        return self.named[name]

    def get(self, name: str, default: Any = None) -> Any:
        """Return a named public value."""
        node = self.named.get(name)
        if node is None:
            return default
        if node.record.stored_value:
            return node.record.value
        named_values = self.diagnostics.get("named_values", {})
        return named_values.get(name, default)

    @staticmethod
    def _is_node(value: object) -> TypeGuard[ResultNode]:
        """Distinguish node references from calculator objects and predicates."""
        return isinstance(value, ResultNode)

    def node(self, id_or_name: str) -> ResultNode:
        """Return a node by node id or registered name."""
        from .query import ResultQuery

        return ResultQuery.resolve_node(self, id_or_name)

    def has_errors(self) -> bool:
        """Whether any errors were collected during the run."""
        return bool(self.errors)

    def has_warnings(self) -> bool:
        """Whether any warnings were collected during the run."""
        return bool(self.warnings)

    def raise_if_errors(self) -> None:
        """Raise a :class:`RuntimeError` for the first collected error."""
        if not self.errors:
            return
        first = self.errors[0]
        raise RuntimeError(f"{first.error_type}: {first.message}")

    def report_trace_timeline(self, *, show_ids: bool = False, include_observer: bool = True) -> TextReport:
        """Return a trace timeline for the run."""
        lines: list[str] = []
        for event in self.diagnostics.trace():
            node_suffix = f" [{event.node_id}]" if show_ids else ""
            access_suffix = ""
            if include_observer and event.event == "leave":
                observation = self.observations.of(event.node_id)
                access_text = format_observation_access(observation, phase=event.phase, include_reads=True)
                if access_text:
                    access_suffix = f" {access_text}"
            lines.append(
                f"{'  ' * event.depth}{event.node_name}{node_suffix} {event.phase}:{event.event}{access_suffix}"
            )
        return TextReport("Trace timeline", "\n".join(lines))

    def report_trace_tree(self, *, show_ids: bool = False) -> TextReport:
        """Return the stored execution trace tree."""
        text = self.reports.get("trace_tree", "")
        if show_ids:
            return TextReport("Trace tree", text)
        lines: list[str] = []
        for line in text.splitlines():
            if " [" in line and line.endswith("]"):
                lines.append(line.rsplit(" [", 1)[0])
            else:
                lines.append(line)
        return TextReport("Trace tree", "\n".join(lines))

    def report_observer(self, *, include_empty: bool = False, show_ids: bool = False) -> TextReport:
        """Return a formatted pynbody field observer report."""
        if not include_empty and not show_ids:
            return TextReport("Observer", self.reports.get("observer", ""))
        return TextReport(
            "Observer",
            render_observer_report(self.observations.all().values(), include_empty=include_empty, show_ids=show_ids),
        )

    def iter_nodes(self) -> list[ResultNode]:
        """Return result nodes in registry order."""
        return list(self.nodes.values())

    def root_children(self) -> list[ResultNode]:
        """Return direct children of the root node."""
        from .query import ResultQuery

        return ResultQuery.children_of(self, self.root)

    def find(self, query: Any, relative_to: str | ResultNode | None = None) -> list[ResultNode]:
        """Return nodes matching a query.

        With ``relative_to=None`` the query selects across all nodes (a node
        reference, exact name, calculator class/instance, signature, a
        predicate callable, or the string constants ``"errors"`` / ``"all"``).
        With ``relative_to`` set to a node (id/name/object) the query is a
        relation name (``"parents"`` / ``"children"`` / ``"ancestors"`` /
        ``"descendants"`` / ``"root"``) returning the related nodes.
        """
        from .query import ResultQuery

        return ResultQuery.find(self, query, relative_to=relative_to)

    def report_node_tree(
        self,
        node: str | ResultNode | None = None,
        *,
        show_ids: bool = False,
        max_depth: int | None = None,
        max_children: int | None = None,
    ) -> TextReport:
        """Return a tree view of evaluated nodes."""
        from .query import ResultQuery

        return TextReport(
            "Node tree",
            ResultQuery.node_tree(self, node=node, show_ids=show_ids, max_depth=max_depth, max_children=max_children),
        )

    def report_summary(self) -> TextReport:
        """Return a compact text summary of the run."""
        from .repr import ResultRepr

        return TextReport("Summary", ResultRepr.summary(self))

    def report_pipeline(
        self,
        *,
        include_perf: bool = True,
        include_trace: bool = False,
        include_cache: bool = False,
        include_errors: bool = True,
        include_execution_tree: bool = False,
        show_ids: bool = False,
        max_depth: int | None = None,
        max_children: int | None = None,
    ) -> TextReport:
        """Return a multi-section text report for the run."""
        from .repr import ResultRepr

        return TextReport(
            "Pipeline",
            ResultRepr.pipeline_report(
                self,
                include_perf=include_perf,
                include_trace=include_trace,
                include_cache=include_cache,
                include_errors=include_errors,
                include_execution_tree=include_execution_tree,
                show_ids=show_ids,
                max_depth=max_depth,
                max_children=max_children,
            ),
        )


register_annotation_names(Result=Result, ResultNode=ResultNode)
