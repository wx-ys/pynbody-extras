"""Duck-typed view objects for :class:`Result` data members.

``Result.named`` / ``.errors`` / ``.warnings`` historically behave exactly like
a ``dict`` and a ``list``, but the presentation layer also wants to render them
as sectioned views across the three display styles.  Rather than change those
fields to a different type, this module wraps the existing dict/list in a
``ViewObject`` subclass that *keeps* the dict/list protocol (``__getitem__``,
``keys``, ``items``, ``__iter__``, ``__len__``, ``__bool__``, ``__eq__``) while
also being renderable by :class:`~pynbodyext.calculate.display.ViewObject`.

These views use the owning result for name resolution without importing the result model.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import IndexedSimArray

from pynbodyext.calculate.display import InfoView, ViewObject, compact_repr

if TYPE_CHECKING:
    from collections.abc import Mapping


def _named_preview(values: Mapping[str, Any]) -> str:
    names = tuple(islice(values, 6))
    preview = compact_repr(names, max_length=96)
    return f"{preview} +{len(values) - len(names)} more" if len(values) > len(names) else preview


def _array_preview(value: np.ndarray | IndexedSimArray, max_length: int) -> str:
    """IndexedSimArray.__repr__ materializes the particle selection, even for a short preview."""
    try:
        description = f"shape={value.shape}, dtype={value.dtype}"
        small = isinstance(value, np.ndarray) and value.size <= 6 and not value.dtype.hasobject
    except Exception:
        return f"<{type(value).__name__}>"
    try:
        units = getattr(value, "units", None)
        unit_label = str(units) if units is not None else ""
    except Exception:
        unit_label = "unavailable"
    if small:
        text = compact_repr(value, max_length=max_length + 1)
        if len(text) <= max_length and (not unit_label or unit_label in text):
            return text
    suffix = f", units={unit_label}" if unit_label else ""
    return f"{type(value).__name__}({description}{suffix})"


def _value_preview(value: Any, *, max_length: int = 180, _depth: int = 0) -> str:
    """Keep small pipeline outputs readable without calling repr on nested lazy arrays."""
    if isinstance(value, (np.ndarray, IndexedSimArray)):
        return _array_preview(value, max_length)
    if type(value) in (dict, list, tuple):
        if _depth >= 2 or len(value) > 6:
            return f"{type(value).__name__}(len={len(value)})"

        def preview(item: Any) -> str:
            return _value_preview(item, max_length=max_length, _depth=_depth + 1)

        if isinstance(value, dict):
            text = "{" + ", ".join(f"{preview(k)}: {preview(v)}" for k, v in value.items()) + "}"
        else:
            left, right = ("[", "]") if isinstance(value, list) else ("(", ",)" if len(value) == 1 else ")")
            text = left + ", ".join(map(preview, value)) + right
        return text if len(text) <= max_length else text[: max_length - 3] + "..."
    return compact_repr(value, max_length=max_length)


def _line_count(text: str) -> str:
    lines = len(text.splitlines())
    return f"{lines} line" if lines == 1 else f"{lines} lines"


def as_view(value: Any, view_cls: Any, **kwargs: Any) -> Any:
    """Return *value* wrapped in *view_cls* unless it already is one.

    Typed loosely so ``Result.__post_init__`` can defensively wrap raw
    dicts/lists without tripping unreachable-branch checks.
    """
    return value if isinstance(value, view_cls) else view_cls(value, **kwargs)


class NamedView(ViewObject, dict[str, Any]):
    """A ``Result.named`` view that still behaves like the previous dict."""

    __hash__ = None

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        dict.__init__(self, data or {})

    def _title(self) -> str:
        return "Named"

    def _summary(self) -> str:
        return f"named={_named_preview(self)}"

    def _sections(self) -> list[tuple[str | None, str]]:
        return [(None, "\n".join(f"{key}: {compact_repr(value)}" for key, value in self.items()))]


class _MessageList(ViewObject, list[Any]):
    """A list with the shared compact and expanded diagnostic displays."""

    def __init__(self, data: list[Any] | None = None) -> None:
        list.__init__(self, data or [])

    def _summary(self) -> str:
        return f"{self._title().lower()}={len(self)}"

    def _sections(self) -> list[tuple[str | None, str]]:
        return [(None, "\n".join(map(str, self)))]


class ErrorListView(_MessageList):
    """Errors collected during execution."""

    def _title(self) -> str:
        return "Errors"

    def _sections(self) -> list[tuple[str | None, str]]:
        messages = [
            f"{error.phase or '-'} | {error.error_type}: {error.message}"
            if hasattr(error, "error_type")
            else str(error)
            for error in self
        ]
        return [(None, "\n".join(messages))]


class WarningListView(_MessageList):
    """Warnings collected during execution."""

    def _title(self) -> str:
        return "Warnings"


class NamedValuesView(InfoView, dict[str, Any]):
    """``Result.named_values``: ``{name: public_value}`` that renders itself.

    Mirrors the ``Named values`` section of the result card, so the section and
    the attribute show the same table.
    """

    __hash__ = None

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        dict.__init__(self, data or {})

    def _display_title(self) -> str:
        return "Named values"

    def _display_rows(self) -> list[tuple[str, Any]]:
        if not self:
            return [("values", "-")]
        return [(name, _value_preview(value)) for name, value in self.items()]


class ReportsView(InfoView, dict[str, str]):
    """``Result.reports``: ``{name: report_text}`` with a :meth:`names` helper.

    Behaves like the previous plain ``dict`` — the report texts are still the
    values, reachable as ``result.reports[name]`` — but renders as a compact
    table of report names instead of dumping every report body into a repr.
    """

    __hash__ = None

    def __init__(self, data: dict[str, str] | None = None) -> None:
        dict.__init__(self, data or {})

    def names(self) -> tuple[str, ...]:
        """Names of the available reports."""
        return tuple(self.keys())

    def _display_title(self) -> str:
        return "Reports"

    def _display_rows(self) -> list[tuple[str, Any]]:
        if not self:
            return [("reports", "-")]
        return [(name, _line_count(text)) for name, text in self.items()]


class DiagnosticsView(InfoView, dict[str, Any]):
    """``Result.diagnostics``: raw diagnostic payloads plus typed accessors.

    Renders as a compact table of stream name -> payload size instead of dumping
    every raw event; the payloads stay reachable through the typed accessors.
    """

    __hash__ = None

    def __init__(self, data: dict[str, Any] | None = None) -> None:
        dict.__init__(self, data or {})

    def names(self) -> tuple[str, ...]:
        """Names of the available diagnostic payloads."""
        return tuple(self.keys())

    def _display_title(self) -> str:
        return "Diagnostics"

    def _display_rows(self) -> list[tuple[str, Any]]:
        if not self:
            return [("streams", "-")]
        rows: list[tuple[str, Any]] = []
        for name, payload in self.items():
            size: Any = len(payload) if isinstance(payload, (list, dict, tuple, set)) else "-"
            rows.append((name, size))
        return rows

    def trace(self) -> list[Any]:
        """Raw trace events (``"trace_events"`` payload)."""
        return list(self.get("trace_events", []))

    def cache(self) -> list[Any]:
        """Raw cache events (``"cache_events"`` payload)."""
        return list(self.get("cache_events", []))

    def logs(self) -> list[Any]:
        """Runtime log events (``"log_events"`` payload)."""
        return list(self.get("log_events", []))

    def observer(self) -> list[Any]:
        """pynbody field-observer events (``"observer_events"`` payload)."""
        return list(self.get("observer_events", []))


class ObservationsView(InfoView, dict[str, Any]):
    """``Result.observations``: per-node field-access observations, ``.of(node)``.

    Keeps a back-reference to the owning :class:`Result` so a node *name* can be
    resolved to its observation.
    """

    __hash__ = None

    def __init__(self, data: dict[str, Any] | None = None, owner: Any = None) -> None:
        dict.__init__(self, data or {})
        self._owner = owner

    def _display_title(self) -> str:
        return "Observations"

    def _display_rows(self) -> list[tuple[str, Any]]:
        rows: list[tuple[str, Any]] = []
        for node_id, observation in self.items():
            label = getattr(observation, "node_label", None) or node_id
            events = len(getattr(observation, "events", ()) or ())
            rows.append((label, f"{events} event" if events == 1 else f"{events} events"))
        return rows or [("observations", "-")]

    def of(self, node: Any) -> Any:
        """Return the access observation for *node* (node id, name, or node object)."""
        key = getattr(node, "node_id", node)
        if key in self or self._owner is None:
            return self.get(key)
        try:
            resolved = self._owner.node(key)
        except KeyError:
            return None
        return self.get(resolved.node_id) if self else resolved.run.observation

    def all(self) -> dict[str, Any]:
        """Effective per-node observations, falling back to each node's own record."""
        if self:
            return dict(self)
        if self._owner is not None:
            return {
                node_id: node.run.observation
                for node_id, node in self._owner.nodes.items()
                if node.run.observation is not None
            }
        return {}
