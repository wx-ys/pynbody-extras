"""Progress event and sink support for calculator execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from pynbodyext.calculate.display import format_time
from pynbodyext.log import logger

ProgressVerbosity = Literal["run", "node", "phase", "debug"]


if TYPE_CHECKING:
    import logging


def _node_ref(node_id: str) -> str:
    return f"n{node_id.rsplit(':', 1)[-1]}"


@dataclass(slots=True)
class RunProgressEvent:
    """Progress event emitted at the start and end of a calculator run.

    Attributes
    ----------
    run_id : str
        Invocation identifier.
    root_name : str
        Name of the root operation.
    status : str or None
        Lifecycle status when known.
    started_at : float or None
        Start timestamp, absent until observed.
    finished_at : float or None
        End timestamp when available.
    elapsed_s : float or None
        Elapsed seconds, unavailable before completion.
    total_nodes : int or None
        Expected number of nodes, if known.
    node_count : int or None
        Observed node count so far.
    warning_count : int or None
        Accumulated warning count.
    error_count : int or None
        Accumulated failure count.

    Notes
    -----
    Use run_id to pair the start and finish of the same invocation. Final counts and
    elapsed time may be absent at startup. Check status and error_count before
    interpreting a completed run as successful.

    Examples
    --------
    Compare the final event with the completed graph.

    >>> from pynbodyext.calculate import NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> records = []
    >>> class Summary(NullProgressSink):
    ...     def on_run_end(self, event):
    ...         records.append(event)
    >>> result = ParamSum("mass").run(sim, progress=Summary())
    >>> assert records[0].node_count == len(result.nodes)
    """

    run_id: str
    root_name: str
    status: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float | None = None
    total_nodes: int | None = None
    node_count: int | None = None
    warning_count: int | None = None
    error_count: int | None = None


@dataclass(slots=True)
class NodeProgressEvent:
    """Progress event emitted for one calculator node.

    Attributes
    ----------
    run_id : str
        Invocation identifier.
    node_id : str
        Execution node identifier.
    node_name : str
        Human-readable node name.
    kind : str
        Normalized node category.
    depth : int
        Nesting depth in the current evaluation.
    status : str or None
        Lifecycle status when known.
    started_at : float or None
        Start timestamp, absent until observed.
    finished_at : float or None
        End timestamp when available.
    elapsed_s : float or None
        Elapsed seconds, unavailable before completion.
    from_cache : bool
        Whether the result came from a cache.
    access_summary : str or None
        Optional summary of observed field accesses.

    Notes
    -----
    Correlate events by run_id and node_id. The same label may occur at several depths.
    Check from_cache when interpreting a short elapsed time, since reuse can avoid the
    numerical work entirely.

    Examples
    --------
    Collect finished nodes for a single mass measurement.

    >>> from pynbodyext.calculate import NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> finished = []
    >>> class Nodes(NullProgressSink):
    ...     def on_node_end(self, event):
    ...         finished.append(event.node_id)
    >>> result = ParamSum("mass").run(sim, progress=Nodes())
    >>> assert finished == [result.root.node_id]
    """

    run_id: str
    node_id: str
    node_name: str
    kind: str
    depth: int
    status: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float | None = None
    from_cache: bool = False
    access_summary: str | None = None


@dataclass(slots=True)
class PhaseProgressEvent:
    """Progress event emitted for one named node phase.

    Attributes
    ----------
    run_id : str
        Invocation identifier.
    node_id : str
        Execution node identifier.
    node_name : str
        Human-readable node name.
    phase : str
        Name of the measured phase.
    depth : int
        Current nesting depth.
    status : str or None
        Lifecycle status when known.
    started_at : float or None
        Start timestamp, absent until observed.
    finished_at : float or None
        End timestamp when available.
    elapsed_s : float or None
        Elapsed seconds, unavailable before completion.
    access_summary : str or None
        Optional summary of observed field accesses.

    Notes
    -----
    A phase measures part of a node's execution. Use the run, node, phase and event order
    to pair boundaries. Its elapsed seconds can include work in nested dependencies, so
    adding nested durations can overstate total time.

    Examples
    --------
    Record which phases have ended during a property measurement.

    >>> from pynbodyext.calculate import NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> phases = []
    >>> class Phases(NullProgressSink):
    ...     def on_phase_end(self, event):
    ...         phases.append(event.phase)
    >>> result = ParamSum("mass").run(sim, progress=Phases())
    >>> assert "calculate" in phases
    """

    run_id: str
    node_id: str
    node_name: str
    phase: str
    depth: int
    status: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    elapsed_s: float | None = None
    access_summary: str | None = None


def _format_count(value: int | None) -> str:
    return str(value) if value is not None else "-"


def _status_text(value: str | None) -> str:
    return value or "-"


progress_logger = logger.getChild("progress")


class ProgressSink(Protocol):
    """Protocol for receiving run, node, and phase progress events.

    Notes
    -----
    Implement start and end callbacks for runs, nodes and phases. Start
    events may lack elapsed time and final status. Use run_id and node_id
    to correlate events across nested evaluations.

    Examples
    --------
    Observe a completed mass measurement on the local snapshot sim.

    >>> from pynbodyext.calculate import NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> completed = []
    >>> class Monitor(NullProgressSink):
    ...     def on_run_end(self, event):
    ...         completed.append(event.run_id)
    >>> result = ParamSum("mass").run(sim, progress=Monitor())
    >>> assert len(completed) == 1 and result.ok
    """

    def on_run_start(self, event: RunProgressEvent) -> None:
        """Handle the start of a calculator run."""
        ...

    def on_run_end(self, event: RunProgressEvent) -> None:
        """Handle the end of a calculator run."""
        ...

    def on_node_start(self, event: NodeProgressEvent) -> None:
        """Handle the start of a node evaluation."""
        ...

    def on_node_end(self, event: NodeProgressEvent) -> None:
        """Handle the end of a node evaluation."""
        ...

    def on_phase_start(self, event: PhaseProgressEvent) -> None:
        """Handle the start of a node phase."""
        ...

    def on_phase_end(self, event: PhaseProgressEvent) -> None:
        """Handle the end of a node phase."""
        ...


@dataclass(slots=True)
class LoggerProgressSink:
    """Progress sink that writes compact events to the package logger.

    Attributes
    ----------
    verbosity : ProgressVerbosity
        Detail level for run, node, phase or debug output.
    indent : str
        Indentation per nesting level.
    show_ids : bool
        Whether to include node identifiers.
    log : logging.Logger
        Logger that receives the formatted events.

    Notes
    -----
    Node verbosity logs starts and summaries. Phase verbosity also logs completed phases
    and debug includes phase starts. Use node identifiers to distinguish calculations
    with repeated display names.

    Examples
    --------
    Send progress for a scalar calculation to a named Python logger.

    >>> import logging
    >>> from pynbodyext.calculate.runtime import LoggerProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> sink = LoggerProgressSink(log=logging.getLogger("example.mass"))
    >>> r = ParamSum("mass").run(sim, progress=sink)
    >>> assert r.ok and r.value == sim["mass"].sum()
    """

    verbosity: ProgressVerbosity = "node"
    indent: str = "  "
    show_ids: bool = False
    log: logging.Logger = field(default_factory=lambda: progress_logger)

    def _shows_node_summary(self) -> bool:
        return self.verbosity in {"node", "phase", "debug"}

    def _shows_node_start(self) -> bool:
        return self.verbosity in {"node", "phase", "debug"}

    def _shows_phase(self) -> bool:
        return self.verbosity in {"phase", "debug"}

    def _shows_phase_start(self) -> bool:
        return self.verbosity == "debug"

    def _node_prefix(self, depth: int) -> str:
        return ("│  " * max(depth, 0)) + "├─ "

    def _phase_prefix(self, depth: int) -> str:
        return ("│  " * max(depth + 1, 0)) + "├─ "

    def on_run_start(self, event: RunProgressEvent) -> None:
        """Log a run start event."""
        id_suffix = f" [{event.run_id}]" if self.show_ids or self.verbosity == "debug" else ""
        self.log.info("run start %s%s", event.root_name, id_suffix)

    def on_run_end(self, event: RunProgressEvent) -> None:
        """Log a run end event."""
        self.log.info(
            "run end %s status=%s total=%s nodes=%s warnings=%s errors=%s",
            event.root_name,
            _status_text(event.status),
            format_time(event.elapsed_s),
            _format_count(event.node_count),
            _format_count(event.warning_count),
            _format_count(event.error_count),
        )

    def on_node_start(self, event: NodeProgressEvent) -> None:
        """Log a node start event when verbosity includes debug starts."""
        if not self._shows_node_start():
            return
        self.log.info(
            "%s[%s] %s <%s> start",
            self._node_prefix(event.depth),
            _node_ref(event.node_id),
            event.node_name,
            event.kind,
        )

    def on_node_end(self, event: NodeProgressEvent) -> None:
        """Log a node end event when verbosity includes node summaries."""
        if not self._shows_node_summary():
            return

        cache_suffix = " cache-hit" if event.from_cache else ""
        access_suffix = f" {event.access_summary}" if event.access_summary else ""
        self.log.info(
            "%s[%s] %s <%s> %s %s%s%s",
            self._node_prefix(event.depth),
            _node_ref(event.node_id),
            event.node_name,
            event.kind,
            _status_text(event.status),
            format_time(event.elapsed_s),
            cache_suffix,
            access_suffix,
        )

    def on_phase_start(self, event: PhaseProgressEvent) -> None:
        """Log a phase start event when verbosity includes debug starts."""
        if not self._shows_phase_start():
            return
        self.log.info("%s[%s] phase %s start", self._phase_prefix(event.depth), _node_ref(event.node_id), event.phase)

    def on_phase_end(self, event: PhaseProgressEvent) -> None:
        """Log a phase summary event."""
        if not self._shows_phase():
            return
        access_suffix = f" {event.access_summary}" if event.access_summary else ""
        self.log.info(
            "%s[%s] phase %s %s %s%s",
            self._phase_prefix(event.depth),
            _node_ref(event.node_id),
            event.phase,
            _status_text(event.status),
            format_time(event.elapsed_s),
            access_suffix,
        )


@dataclass(slots=True)
class TqdmProgressSink:
    """Optional tqdm-backed progress bar sink.

    Falls back to LoggerProgressSink when tqdm is unavailable.

    Examples
    --------
    Configure a transient bar for a local calculation with tqdm installed.

    >>> from pynbodyext.calculate.runtime import TqdmProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> bar = TqdmProgressSink(leave=False)
    >>> run = ParamSum("mass").run(sim, progress=bar)
    >>> assert run.ok and run.value == sim["mass"].sum()
    """

    verbosity: ProgressVerbosity = "node"
    leave: bool = True
    mininterval: float = 0.1
    show_current: bool = True

    _bar: Any = field(init=False, default=None)
    _fallback: LoggerProgressSink | None = field(init=False, default=None)
    _warned_fallback: bool = field(init=False, default=False)

    def _ensure_backend(self, event: RunProgressEvent) -> None:
        if self._bar is not None or self._fallback is not None:
            return

        try:
            from tqdm.auto import tqdm
        except Exception:
            self._fallback = LoggerProgressSink(verbosity=self.verbosity)
            if not self._warned_fallback:
                progress_logger.warning("tqdm unavailable, falling back to LoggerProgressSink")
                self._warned_fallback = True
            return

        self._bar = tqdm(
            total=event.total_nodes if event.total_nodes and event.total_nodes > 0 else None,
            desc=event.root_name,
            leave=self.leave,
            dynamic_ncols=True,
            mininterval=self.mininterval,
        )

    def _set_postfix(self, text: str) -> None:
        if self._bar is not None and self.show_current:
            self._bar.set_postfix_str(text[:96], refresh=False)

    def on_run_start(self, event: RunProgressEvent) -> None:
        """Initialize the progress backend and set the total node count when available."""
        self._ensure_backend(event)
        if self._fallback is not None:
            self._fallback.on_run_start(event)
            return

        if self._bar is not None and self._bar.total is None and event.total_nodes:
            self._bar.total = event.total_nodes
            self._bar.refresh()

    def on_run_end(self, event: RunProgressEvent) -> None:
        """Reconcile the node count, display final status and elapsed time, and close the progress bar."""
        if self._fallback is not None:
            self._fallback.on_run_end(event)
            return

        if self._bar is None:
            return

        if event.node_count is not None and self._bar.n < event.node_count:
            self._bar.n = event.node_count
            self._bar.refresh()

        status = _status_text(event.status)
        total = format_time(event.elapsed_s)
        self._set_postfix(f"status={status} total={total}")

        self._bar.close()
        self._bar = None

    def on_node_start(self, event: NodeProgressEvent) -> None:
        """Announce the start of a calculator node in debug mode."""
        if self._fallback is not None:
            self._fallback.on_node_start(event)
            return
        if self.verbosity == "debug":
            self._set_postfix(f"{event.node_name} start")

    def on_node_end(self, event: NodeProgressEvent) -> None:
        """Advance the bar for an uncached node and show execution details at the selected verbosity."""
        if self._fallback is not None:
            self._fallback.on_node_end(event)
            return

        if self._bar is None:
            return

        if not event.from_cache:
            self._bar.update(1)

        if self.verbosity in {"node", "phase", "debug"}:
            cache_suffix = " cache-hit" if event.from_cache else ""
            access_suffix = f" {event.access_summary}" if event.access_summary else ""
            self._set_postfix(
                f"{event.node_name} {_status_text(event.status)} {format_time(event.elapsed_s)}{cache_suffix}{access_suffix}"
            )

    def on_phase_start(self, event: PhaseProgressEvent) -> None:
        """Announce the start of a named node phase in debug mode."""
        if self._fallback is not None:
            self._fallback.on_phase_start(event)
            return
        if self.verbosity == "debug":
            self._set_postfix(f"{event.node_name}:{event.phase} start")

    def on_phase_end(self, event: PhaseProgressEvent) -> None:
        """Display the completed phase's status, duration and available field access summary."""
        if self._fallback is not None:
            self._fallback.on_phase_end(event)
            return
        if self.verbosity in {"phase", "debug"}:
            access_suffix = f" {event.access_summary}" if event.access_summary else ""
            self._set_postfix(
                f"{event.node_name}:{event.phase} {_status_text(event.status)} {format_time(event.elapsed_s)}{access_suffix}"
            )


BasicProgressSink = LoggerProgressSink


@dataclass(slots=True)
class CompositeProgressSink:
    """Progress sink that forwards events to multiple sinks.

    Attributes
    ----------
    sinks : tuple[ProgressSink, ...]
        Ordered recipients. Each callback receives the same event object.

    Notes
    -----
    Dispatch is synchronous and follows the order of the sinks. Mutating an event can
    change what the next sink sees. A callback that raises can interrupt forwarding of
    the same event to the remaining sinks.

    Examples
    --------
    Deliver a run notification to two independent listeners.

    >>> from pynbodyext.calculate.runtime import CompositeProgressSink, NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> starts = []
    >>> class Counter(NullProgressSink):
    ...     def on_run_start(self, event):
    ...         starts.append(event.run_id)
    >>> sink = CompositeProgressSink((Counter(), Counter()))
    >>> result = ParamSum("mass").run(sim, progress=sink)
    >>> assert len(starts) == 2 and starts[0] == starts[1]
    """

    sinks: tuple[ProgressSink, ...]

    def on_run_start(self, event: RunProgressEvent) -> None:
        """Forward a run start event to all sinks."""
        for sink in self.sinks:
            sink.on_run_start(event)

    def on_run_end(self, event: RunProgressEvent) -> None:
        """Forward a run end event to all sinks."""
        for sink in self.sinks:
            sink.on_run_end(event)

    def on_node_start(self, event: NodeProgressEvent) -> None:
        """Forward a node start event to all sinks."""
        for sink in self.sinks:
            sink.on_node_start(event)

    def on_node_end(self, event: NodeProgressEvent) -> None:
        """Forward a node end event to all sinks."""
        for sink in self.sinks:
            sink.on_node_end(event)

    def on_phase_start(self, event: PhaseProgressEvent) -> None:
        """Forward a phase start event to all sinks."""
        for sink in self.sinks:
            sink.on_phase_start(event)

    def on_phase_end(self, event: PhaseProgressEvent) -> None:
        """Forward a phase end event to all sinks."""
        for sink in self.sinks:
            sink.on_phase_end(event)


@dataclass(slots=True)
class NullProgressSink:
    """Progress sink that ignores all events.

    Notes
    -----
    Selected for disabled progress. All run, node and phase notifications
    are accepted without emitting output.

    Examples
    --------
    Silence progress on a mass measurement without suppressing its result.

    >>> from pynbodyext.calculate import NullProgressSink
    >>> from pynbodyext.properties import ParamSum
    >>> run = ParamSum("mass").run(sim, progress=NullProgressSink())
    >>> assert run.ok and run.value == sim["mass"].sum()
    """

    def on_run_start(self, event: RunProgressEvent) -> None:
        """Ignore a run start event."""
        return None

    def on_run_end(self, event: RunProgressEvent) -> None:
        """Ignore a run end event."""
        return None

    def on_node_start(self, event: NodeProgressEvent) -> None:
        """Ignore a node start event."""
        return None

    def on_node_end(self, event: NodeProgressEvent) -> None:
        """Ignore a node end event."""
        return None

    def on_phase_start(self, event: PhaseProgressEvent) -> None:
        """Ignore a phase start event."""
        return None

    def on_phase_end(self, event: PhaseProgressEvent) -> None:
        """Ignore a phase end event."""
        return None


def resolve_progress_sink(
    progress: bool | str | ProgressSink | list[ProgressSink] | tuple[ProgressSink, ...] | None,
) -> ProgressSink:
    """Normalize a progress option into a ProgressSink.

    Parameters
    ----------
    progress : bool, str, ProgressSink, sequence or None
        Disable with False or None, use the node logger with True, or supply custom recipients.

    Returns
    -------
    ProgressSink
        Event handler for the requested level or combination.

    See Also
    --------
    CompositeProgressSink : Forward callbacks to multiple sinks.

    Notes
    -----
    The bar option combines a node logger and a progress bar. Use bar-only for a single
    bar without the accompanying log stream. A list or tuple forwards each event to the
    recipients in the supplied order.

    Examples
    --------
    Standalone setup without emitting log output.

    >>> from pynbodyext.calculate.runtime.progress import NullProgressSink, resolve_progress_sink
    >>> assert isinstance(resolve_progress_sink(False), NullProgressSink)
    """
    sink: ProgressSink

    if progress is None or progress is False:
        sink = NullProgressSink()
    elif progress is True:
        sink = LoggerProgressSink(verbosity="node")
    elif isinstance(progress, str):
        progress_name = progress.lower()
        if progress_name == "bar":
            sink = CompositeProgressSink((LoggerProgressSink(verbosity="node"), TqdmProgressSink(verbosity="node")))
        elif progress_name.startswith("bar:"):
            verbosity = cast("ProgressVerbosity", progress_name.split(":", 1)[1])
            sink = CompositeProgressSink(
                (LoggerProgressSink(verbosity=verbosity), TqdmProgressSink(verbosity=verbosity))
            )
        elif progress_name == "bar-only":
            sink = TqdmProgressSink(verbosity="node")
        else:
            sink = LoggerProgressSink(verbosity=cast("ProgressVerbosity", progress_name))
    elif isinstance(progress, list):
        sink = CompositeProgressSink(tuple(progress))
    elif isinstance(progress, tuple):
        sink = CompositeProgressSink(progress)
    else:
        sink = progress

    return sink
