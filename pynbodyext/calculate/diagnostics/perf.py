"""Performance collection utilities for calculator phases.

This module contains the timing and memory helpers used to measure calculator
execution phases.  The engine records per-phase timing and optional memory
statistics, then aggregates them into :class:`PerfSummary` objects stored in the
final :class:`Result`.

Most users interact with performance data indirectly through run options and
result summaries rather than by instantiating the collector classes directly.

What This Module Provides
-------------------------
The key public pieces here are:

- :class:`PerfCollector`, which records phase timing and optional memory usage
- :class:`PerfFormatter`, which formats timing and memory values for display

How Performance Recording Is Used
---------------------------------
When performance collection is enabled, each node phase may record:

- wall-clock elapsed time
- memory change measured through ``tracemalloc``
- optional RSS change when ``psutil`` is available

These measurements are then folded into node-level phase records and the final
aggregate performance summary.

Typical User Workflow
---------------------
In normal analysis code, performance reporting is enabled through run options::

    result = calc.run(sim, progress="phase", perf_time=True, perf_memory=True)
    print(result.perf_summary)
    print(result.reports["perf"])

This is the recommended public-facing workflow.

Direct Collector Example
------------------------
Direct use of :class:`PerfCollector` is mainly useful in tests or internal
experiments::

    collector = PerfCollector()

    with collector.phase("example", measure_time=True, measure_memory=False) as record:
        total = sum(range(1000))

    print(record.elapsed_s)

Formatting Example
------------------
The formatter helpers are useful when building custom textual reports::

    print(PerfFormatter.format_time(0.0025))
    print(PerfFormatter.format_mem(1024 * 1024))

When This Module Matters
------------------------
This module is most relevant when you are:

- profiling a large calculator graph
- checking whether a shared dependency is a bottleneck
- writing custom performance reports
- testing framework-level timing and memory instrumentation

Notes
-----
Timing data is usually more portable than memory data.  Memory reporting depends
on the runtime environment and may differ depending on whether ``psutil`` is
installed and which Python allocator behavior is active.
"""

from __future__ import annotations

import os
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

try:
    import psutil

    _HAS_PSUTIL = True
except Exception:
    psutil = None
    _HAS_PSUTIL = False

from pynbodyext.calculate.display import InfoView, format_mem, format_time

if TYPE_CHECKING:
    import logging
    from collections.abc import Iterator

    from pynbodyext.calculate.result.result import ResultNode


@dataclass(slots=True, repr=False)
class PhaseRecord(InfoView):
    """Timing and memory information for one node phase.

    Attributes
    ----------
    phase : str
        Name of the operation being timed.
    started_at : float
        Monotonic start time in seconds.
    finished_at : float or None
        Monotonic finish time, once complete.
    elapsed_s : float or None
        Difference of finish and start in seconds.
    memory_used : int or None
        Change in traced allocations in bytes, if tracing was enabled.
    memory_peak : int or None
        Traced peak above the starting allocation in bytes.
    rss_used : int or None
        Change in resident process memory in bytes, if available.
    status : str
        Phase completion or failure state.

    Notes
    -----
    Memory deltas can be negative. A missing measurement is distinct from zero.
    Nested phase durations may overlap, so their sum need not equal wall time.

    Examples
    --------
    Inspect timing only after the measured block has finished.

    >>> from pynbodyext.calculate import PerfCollector
    >>> with PerfCollector().phase("load", measure_time=False) as p:
    ...     pass
    >>> assert p.status == "ok" and p.elapsed_s is None
    """

    phase: str
    started_at: float
    finished_at: float | None = None
    elapsed_s: float | None = None
    memory_used: int | None = None
    memory_peak: int | None = None
    rss_used: int | None = None
    status: str = "ok"

    def _display_rows(self) -> list[tuple[str, Any]]:
        return [
            ("phase", self.phase),
            ("elapsed", format_time(self.elapsed_s)),
            ("memory", format_mem(self.memory_used)),
            ("peak", format_mem(self.memory_peak)),
            ("rss", format_mem(self.rss_used)),
            ("status", self.status),
        ]


@dataclass(slots=True, repr=False)
class PerfSummary(InfoView):
    """Aggregate performance counters for a calculator run.

    Attributes
    ----------
    total_time_s : float or None
        Overall measured elapsed seconds, when collected.
    node_count : int
        Number of recorded execution nodes.
    phase_count : int
        Number of recorded node phases.
    cache_hit_count : int
        Successful runtime cache lookups.
    cache_miss_count : int
        Unsuccessful runtime cache lookups.
    cache_store_count : int
        Insertions into the runtime cache.

    See Also
    --------
    pynbodyext.calculate.result.reports.perf_table : Inspect individual phases.

    Notes
    -----
    The elapsed time covers the run. Nested phases can overlap, so summing phase lengths
    can double count work. A missing duration means no timing was collected. Cache
    counters describe runtime lookups and insertions.

    Examples
    --------
    Check a successful single-node calculation on a snapshot sim.

    >>> from pynbodyext.properties import ParamSum
    >>> run = ParamSum("mass").run(sim)
    >>> assert run.perf_summary.node_count == len(run.nodes) == 1
    """

    total_time_s: float | None = None
    node_count: int = 0
    phase_count: int = 0
    cache_hit_count: int = 0
    cache_miss_count: int = 0
    cache_store_count: int = 0

    def _display_title(self) -> str:
        return "Performance"

    def _display_rows(self) -> list[tuple[str, Any]]:
        return [
            ("time", format_time(self.total_time_s)),
            ("nodes", self.node_count),
            ("phases", self.phase_count),
            ("cache hits", self.cache_hit_count),
            ("cache misses", self.cache_miss_count),
            ("cache stores", self.cache_store_count),
        ]


def _get_rss() -> int | None:
    if not _HAS_PSUTIL:
        return None
    try:
        return psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        return None


class PerfFormatter:
    """Human-readable formatting helpers for timing and memory values."""

    @staticmethod
    def format_time(value: float | None) -> str:
        """Format seconds as a compact human-readable duration."""
        return format_time(value)

    @staticmethod
    def format_mem(value: int | None) -> str:
        """Format bytes as a compact human-readable memory value."""
        return format_mem(value)


@dataclass(slots=True)
class PerfCollector:
    """Collect timing and optional memory information for node phases.

    Attributes
    ----------
    tracemalloc_nframe : int
        Number of traceback frames requested when starting allocation tracing.

    Notes
    -----
    Use recorded phase durations to locate costly operations. Compare
    runs made under equivalent tracing and cache settings.

    Examples
    --------
    Time a phase without enabling memory tracing.

    >>> from pynbodyext.calculate import PerfCollector
    >>> timer = PerfCollector()
    >>> with timer.phase("aggregate") as record:
    ...     total = sum(range(5))
    >>> assert total == 10 and record.elapsed_s >= 0 and record.status == "ok"
    """

    tracemalloc_nframe: int = 1
    _tracing_started_here: bool = False

    @contextmanager
    def phase(
        self, phase_name: str, *, measure_time: bool = True, measure_memory: bool = False
    ) -> Iterator[PhaseRecord]:
        """Context manager that records one phase.

        Parameters
        ----------
        phase_name : str
            Name stored in the resulting :class:`PhaseRecord`.
        measure_time, measure_memory : bool
            Enable wall-time and memory measurements.
        """
        record = PhaseRecord(phase=phase_name, started_at=time.perf_counter())
        mem_start = None
        rss_start = None

        try:
            if measure_memory:
                if not tracemalloc.is_tracing():
                    tracemalloc.start(self.tracemalloc_nframe)
                    self._tracing_started_here = True
                mem_start, _ = tracemalloc.get_traced_memory()
                tracemalloc.reset_peak()
                rss_start = _get_rss()

            yield record
            record.status = "ok"
        except Exception:
            record.status = "error"
            raise
        finally:
            record.finished_at = time.perf_counter()
            if measure_time:
                record.elapsed_s = record.finished_at - record.started_at

            if measure_memory:
                mem_end, mem_peak = tracemalloc.get_traced_memory()
                record.memory_used = None if mem_start is None else mem_end - mem_start
                record.memory_peak = None if mem_start is None else mem_peak - mem_start
                rss_end = _get_rss()
                record.rss_used = None if rss_start is None or rss_end is None else rss_end - rss_start

                if self._tracing_started_here:
                    tracemalloc.stop()
                    self._tracing_started_here = False

    def summary(self, nodes: dict[str, ResultNode], cache_hit_count: int = 0) -> PerfSummary:
        """Return aggregate performance counters for evaluated nodes."""
        started: list[float] = []
        finished: list[float] = []

        for node in nodes.values():
            for phase in node.run.phases:
                started.append(phase.started_at)
                if phase.finished_at is not None:
                    finished.append(phase.finished_at)

        total_time = None
        if started and finished:
            total_time = max(finished) - min(started)

        return PerfSummary(total_time_s=total_time, node_count=len(nodes), cache_hit_count=cache_hit_count)

    def report_text(self, nodes: dict[str, ResultNode], title: str = "") -> str:
        """Render a text performance table."""
        lines: list[str] = []
        if title:
            lines.append(title)

        header = "Node                           | Phase           | Time         | Mem Used       | Peak Mem       | RSS Delta"
        lines.append("-" * len(header))
        lines.append(header)
        lines.append("-" * len(header))

        for node in nodes.values():
            node_name = node.name or node.kind
            node_label = f"{node_name} [{node.node_id}]"
            for phase in node.run.phases:
                lines.append(
                    f"{node_label[:30]:<30} | "
                    f"{phase.phase[:15]:<15} | "
                    f"{PerfFormatter.format_time(phase.elapsed_s):>12} | "
                    f"{PerfFormatter.format_mem(phase.memory_used):>14} | "
                    f"{PerfFormatter.format_mem(phase.memory_peak):>14} | "
                    f"{PerfFormatter.format_mem(phase.rss_used):>10}"
                )

        lines.append("-" * len(header))
        summary = self.summary(nodes)
        lines.append(
            f"{'Total':<30} | {'-':<15} | "
            f"{PerfFormatter.format_time(summary.total_time_s):>12} | "
            f"{'-':>14} | {'-':>14} | {'-':>10}"
        )
        lines.append("-" * len(header))
        return "\n".join(lines)

    def report(self, nodes: dict[str, ResultNode], logger: logging.Logger | None = None, title: str = "") -> str:
        """Return the performance report and optionally log it."""
        text = self.report_text(nodes, title=title)
        if logger is not None:
            logger.info("\n%s", text)
        return text
