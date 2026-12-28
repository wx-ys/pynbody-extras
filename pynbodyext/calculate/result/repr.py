"""Cards and text summaries for :class:`Result` and :class:`ResultNode`.

:class:`ResultRepr` is a stateless helper (static methods only).  The HTML of a
result object is described once, as a :class:`~pynbodyext.calculate.display.Card`
(``result_card`` / ``result_node_card``); the active repr style turns the card into
markup, so the ``rich`` and ``simple`` views always carry the same fields.

Card sections:

- node: Value, Phases, Observation, Observation fields, Error, Traceback
- result: Named values, Warnings, Errors, Provenance, Execution tree, Performance,
  Cache — each a drill-down named after the attribute that shows it
  (``result.execution_tree``), which the ``simple`` card lists instead of inlining.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import IndexedSimArray

from pynbodyext.calculate.display import (
    _INLINE_GRAPH_LIMIT,
    Badge,
    Block,
    Card,
    Code,
    Fields,
    Metrics,
    Pre,
    Section,
    Table,
    _defer_graph_details,
    compact_repr,
    display_value,
    format_mem,
    format_time,
)

from .enums import BuiltinKinds
from .query import ResultQuery
from .views import _named_preview, _value_preview

if TYPE_CHECKING:
    from .result import Result, ResultNode


class ResultRepr:
    # ── Status helpers ─────────────────────────────────────────────────────────

    """Build text and HTML representations from an existing result and its nodes.

    Rendering consumes recorded metadata and summaries. Use result reports
    when a performance table or cache diagnostics are needed as plain text.

    See Also
    --------
    ResultQuery : Select a node or subtree before rendering.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Render a concise
    summary for inspection. Use the structured value for computations.

    >>> from pynbodyext.calculate.result.repr import ResultRepr
    >>> from pynbodyext.properties import ParamSum
    >>> result = ParamSum("mass").run(sim)
    >>> text = ResultRepr.result_repr(result)
    >>> assert isinstance(text, str) and "Result" in text
    >>> assert float(result.value) == 4
    """

    @staticmethod
    def _tone_for_status(status: Any) -> str:
        text = str(display_value(status)).lower()
        if text in {"ok", "success", "ready", "true"}:
            return "ok"
        if text in {"pending", "running", "partial", "warning"}:
            return "warn"
        if text in {"error", "failed", "false"}:
            return "error"
        return "neutral"

    @staticmethod
    def _status_badge(status: Any) -> Badge:
        return Badge(display_value(status), ResultRepr._tone_for_status(status))

    @staticmethod
    def _short_class_name(path: str | None) -> str:
        if not path:
            return "-"
        return path.rsplit(".", 1)[-1]

    @staticmethod
    def _format_field_set(values: set[str], *, limit: int = 6) -> str:
        if not values:
            return "-"
        items = sorted(values)
        if len(items) <= limit:
            return ", ".join(items)
        hidden = len(items) - limit
        return f"{', '.join(items[:limit])}, +{hidden}"

    # ── ResultNode ─────────────────────────────────────────────────────────────

    @staticmethod
    def result_node_repr(node: ResultNode) -> str:
        """Summarize a node's identity, status and available value or summary for a text representation."""
        parts = [
            f"label={node.label!r}",
            f"kind={display_value(node.kind)!r}",
            f"status={display_value(node.status)!r}",
        ]
        if node.record.stored_value:
            parts.append(f"value={_value_preview(node.record.value, max_length=60)}")
        elif node.record.value_summary is not None:
            parts.append(f"summary={compact_repr(node.record.value_summary, max_length=80)}")
        if node.children:
            parts.append(f"children={len(node.children)}")
        if node.run.error is not None:
            parts.append(f"error={node.run.error.error_type!r}")
        if node.run.observation is not None and node.run.observation.event_count:
            parts.append(f"observer_events={node.run.observation.event_count}")
        return f"ResultNode({', '.join(parts)})"

    @staticmethod
    def _node_value_blocks(node: ResultNode) -> list[Block]:
        value_rows: list[tuple[str, Any]] = []
        if node.record.value_summary is not None:
            # One source of truth: the summary renders its own rows, so the node
            # card and a standalone ``node.record.value_summary`` always agree.
            value_rows.extend(node.record.value_summary._display_rows())
        if node.record.stored_value:
            value_rows.append(("public value", _value_preview(node.record.value, max_length=220)))
        if node.record.stored_raw:
            value_rows.append(("raw value", _value_preview(node.record.raw_value, max_length=220)))
        if not value_rows:
            return []
        return [Section("Value", [Fields(value_rows, monospace=True)])]

    @staticmethod
    def _node_phase_blocks(node: ResultNode) -> list[Block]:
        if not node.run.phases:
            return []
        rows = [
            [
                phase.phase,
                format_time(phase.elapsed_s),
                format_mem(phase.memory_used),
                format_mem(phase.memory_peak),
                format_mem(phase.rss_used),
                ResultRepr._status_badge(phase.status),
            ]
            for phase in node.run.phases
        ]
        table = Table(
            ["phase", "time", "mem", "peak", "rss", "status"], rows, nowrap=True, monospace=True, min_width="48rem"
        )
        return [Section("Phases", [table])]

    @staticmethod
    def _node_observer_blocks(node: ResultNode) -> list[Block]:
        observation = node.run.observation
        if observation is None:
            return []
        blocks: list[Block] = [Section("Observation", [Fields(observation._display_rows(), monospace=True)])]
        lines: list[str] = []
        if observation.reads:
            lines.append(f"reads: {ResultRepr._format_field_set(observation.reads)}")
        if observation.dirty_fields:
            lines.append(f"dirty: {ResultRepr._format_field_set(observation.dirty_fields)}")
        if observation.deletes:
            lines.append(f"deletes: {ResultRepr._format_field_set(observation.deletes)}")
        if lines:
            blocks.append(Section("Observation fields", [Pre("\n".join(lines))]))
        return blocks

    @staticmethod
    def _node_error_blocks(node: ResultNode) -> list[Block]:
        error = node.run.error
        if error is None:
            return []
        blocks: list[Block] = [Section("Error", [Fields(error._display_rows())], collapsible=False)]
        if error.traceback_text:
            blocks.append(Section("Traceback", [Pre(error.traceback_text)]))
        return blocks

    @staticmethod
    def result_node_card(node: ResultNode) -> Card:
        """Build a card showing the node's kind, execution status and retained data."""
        record = node.record
        preview: list[tuple[str, Any]] = [("label", node.label)]
        if record.stored_value:
            preview.append(("value", Code(_value_preview(record.value, max_length=96))))
        elif record.value_summary is not None:
            summary = record.value_summary
            description = summary.python_type
            if summary.shape is not None:
                description += f" {summary.shape}"
            if summary.units:
                description += f" {summary.units}"
            preview.append(("summary", Code(description)))
        rows: list[tuple[str, Any]] = [
            ("ref", node.ref),
            (
                "stored",
                (
                    Badge("value" if record.stored_value else "value: no", "ok" if record.stored_value else "neutral"),
                    Badge("raw" if record.stored_raw else "raw: no", "ok" if record.stored_raw else "neutral"),
                ),
            ),
        ]
        if node.class_info.calculator_type is not None:
            rows.append(("calculator", node.class_info.calculator_type))
        semantic_class = node.class_info.semantic_calculator_class_path or node.class_info.calculator_class_path
        if semantic_class is not None:
            rows.append(("class", ResultRepr._short_class_name(semantic_class)))
        if record.policy is not None:
            rows.append(("record", Badge(display_value(record.policy))))

        metrics = Metrics(
            [
                ("parents", len(node.parent_ids)),
                ("children", len(node.children)),
                ("phases", len(node.run.phases)),
                ("events", node.run.observation.event_count if node.run.observation is not None else 0),
            ]
        )
        blocks: list[Block] = [
            *ResultRepr._node_error_blocks(node),
            Section("Overview", [Fields(rows), metrics]),
            *ResultRepr._node_value_blocks(node),
            *ResultRepr._node_phase_blocks(node),
            *ResultRepr._node_observer_blocks(node),
        ]
        badges = [Badge(display_value(node.kind), "info"), ResultRepr._status_badge(node.status)]
        return Card("ResultNode", preview, blocks, badges)

    @staticmethod
    def result_node_html(node: ResultNode) -> str:
        """Render one recorded node as an HTML card in the active style."""
        return ResultRepr.result_node_card(node).html()

    # ── Result ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _root_value(result: Result[Any]) -> str:
        """Show scalar readings and array metadata without inspecting arbitrary payloads."""
        value = result.value
        if result.root.kind == BuiltinKinds.BINND or isinstance(
            value, (bool, int, float, complex, str, np.generic, np.ndarray, IndexedSimArray)
        ):
            return _value_preview(value, max_length=96)
        return type(value).__name__

    @staticmethod
    def result_repr(result: Result[Any]) -> str:
        """Summarize the result type, success flag, node count and any named outputs or diagnostics."""
        parts = [f"value={ResultRepr._root_value(result)}", f"ok={result.ok}", f"nodes={len(result.nodes)}"]
        if result.from_store:
            parts.append("from_store=True")
        if result.named:
            parts.append(f"named={_named_preview(result.named)}")
        if result.warnings:
            parts.append(f"warnings={len(result.warnings)}")
        if result.errors:
            parts.append(f"errors={len(result.errors)}")
        if result.observations:
            parts.append(f"observations={len(result.observations)}")
        return f"Result({', '.join(parts)})"

    @staticmethod
    def _result_metrics(result: Result[Any]) -> Metrics:
        perf = result.perf_summary
        hits, misses = perf.cache_hit_count, perf.cache_miss_count
        cache_total = hits + misses
        hit_rate = f"{hits / cache_total:.0%}" if cache_total else "-"
        # A large shared graph can round to 100% despite real cache misses.
        if hits and misses and hit_rate in {"0%", "100%"}:
            hit_rate = "<1%" if hits < misses else ">99%"
        return Metrics(
            [
                ("nodes", len(result.nodes)),
                ("phases", perf.phase_count),
                ("time", format_time(perf.total_time_s)),
                ("cache", f"{hits} hit / {misses} miss"),
                ("hit rate", hit_rate),
                ("stores", perf.cache_store_count),
            ]
        )

    @staticmethod
    def _result_error_rows(result: Result[Any]) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = []
        seen = set()
        for node in ResultQuery.find_error_nodes(result):
            if node.run.error is None:
                continue
            seen.add(id(node.run.error))
            label = ResultQuery.node_label(node, show_ref=True, show_kind=True)
            message = f"{node.run.error.error_type}: {node.run.error.message}"
            rows.append((node.run.error.phase or "-", (Code(label), message)))
        for error in result.errors:
            if id(error) in seen:
                continue
            seen.add(id(error))
            rows.append((error.phase or "run", f"{error.error_type}: {error.message}"))
        return rows

    @staticmethod
    def _over_display_budget(result: Result[Any]) -> bool:
        """Inspect counts only. A small number of nodes can still have many edges or events."""
        if len(result.nodes) > _INLINE_GRAPH_LIMIT or len(result.reports.get("cache", "")) > 8192:
            return True
        if any(
            len(items) > _INLINE_GRAPH_LIMIT
            for items in (
                result.warnings,
                result.errors,
                result.diagnostics.get("named_values", {}),
                result.diagnostics.get("cache_events", ()),
            )
        ):
            return True
        edges = phases = 0
        for node in result.nodes.values():
            edges += len(node.children)
            phases += len(node.run.phases)
            if edges > _INLINE_GRAPH_LIMIT or phases > 4 * _INLINE_GRAPH_LIMIT:
                return True
        return False

    @staticmethod
    def _result_sections(result: Result[Any], *, has_errors: bool) -> list[Section]:
        """The drill-down sections, each named after the attribute that shows it."""
        sections: list[Section] = []
        if result.diagnostics.get("named_values"):
            sections.append(
                Section.drilldown("Named values", "named_values", lambda: Fields(result.named_values._display_rows()))
            )
        if result.warnings:
            sections.append(
                Section.drilldown(
                    "Warnings",
                    "warnings",
                    lambda: Fields([(f"#{i}", str(w)) for i, w in enumerate(result.warnings, start=1)]),
                )
            )
        if has_errors:
            sections.append(
                Section.drilldown("Errors", "errors", lambda: Fields(ResultRepr._result_error_rows(result)), open=True)
            )
        provenance = result.provenance
        if provenance is not None:
            sections.append(Section.drilldown("Provenance", "provenance", lambda: Fields(provenance._display_rows())))
        sections.extend(
            [
                Section.drilldown("Execution tree", "execution_tree", lambda: Pre(result.execution_tree)),
                Section.drilldown("Performance", "performance", lambda: Pre(result.performance.strip())),
                Section.drilldown("Cache", "cache", lambda: Pre(result.cache.strip())),
            ]
        )
        return sections

    @staticmethod
    def result_card(result: Result[Any]) -> Card:
        """Build a display card for the run's root, value type, status and recorded details."""
        defer = _defer_graph_details(lambda: ResultRepr._over_display_budget(result))
        rows: list[tuple[str, Any]] = [
            ("root", result.root.label[:96] if defer else result.root.label),
            ("value", Code(ResultRepr._root_value(result))),
        ]
        if result.named:
            rows.append(("named", _named_preview(result.named)))
        # A saved or partial run may have a node failure without a collected error.
        failed = None if result.errors else next((n for n in result.nodes.values() if n.run.error is not None), None)
        if result.errors:
            badges = [Badge(f"errors: {len(result.errors)}", "error")]
        elif failed is not None:
            badges = [Badge("node error", "error")]
        else:
            badges = [Badge("ok", "ok")]
        if result.from_store:
            badges.append(Badge("from store", "info"))
        if result.store_ref is not None and result.store_ref.version_id is not None:
            rows.append(("version", Code(result.store_ref.version_id)))
        if result.warnings:
            badges.append(Badge(f"warnings: {len(result.warnings)}", "warn"))
        sections = ResultRepr._result_sections(
            result, has_errors=bool(result.errors) or (failed is not None and not defer)
        )
        metrics = ResultRepr._result_metrics(result)
        if defer:
            badges.append(Badge("summary"))
            error = result.errors[0] if result.errors else failed.run.error if failed is not None else None
            if error is not None:
                message = error.message if len(error.message) <= 160 else error.message[:157] + "..."
                rows.append(("first error", f"{error.error_type}: {message}"))
            if failed is not None:
                rows.append(("failed node", Code(f".get_node({failed.node_id!r})")))
            attrs = tuple(section.attr for section in sections if section.attr)
            return Card("Result", rows, [metrics], badges, deferred_attrs=attrs)
        return Card("Result", rows, [metrics, *sections], badges)

    @staticmethod
    def result_html(result: Result[Any]) -> str:
        """Render the result's display card as HTML using the active style."""
        return ResultRepr.result_card(result).html()
