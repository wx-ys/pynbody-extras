"""Execution support helpers for calculator runtime contexts."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import RUNTIME as _RUNTIME
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from .cache import CacheEvent, ExecutionValue, RuntimeCache
    from .context import ExecutionContext, LogEvent, resolve_value
    from .engine import EvalEngine
    from .input import FilterResult, NodeInput, TransformResult
    from .options import RunOptions
    from .progress import (
        BasicProgressSink,
        CompositeProgressSink,
        LoggerProgressSink,
        NodeProgressEvent,
        NullProgressSink,
        PhaseProgressEvent,
        ProgressSink,
        ProgressVerbosity,
        RunProgressEvent,
        TqdmProgressSink,
        resolve_progress_sink,
    )
    from .runtime import CalcRuntime, TransformRuntime, bind_runtime, current_runtime
    from .scopes import Scope, ScopeSpec, TransformScope


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _RUNTIME, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _RUNTIME.keys())


__all__ = [
    "BasicProgressSink",
    "CacheEvent",
    "CalcRuntime",
    "CompositeProgressSink",
    "ExecutionContext",
    "ExecutionValue",
    "EvalEngine",
    "FilterResult",
    "LogEvent",
    "LoggerProgressSink",
    "NodeProgressEvent",
    "NodeInput",
    "NullProgressSink",
    "PhaseProgressEvent",
    "ProgressSink",
    "ProgressVerbosity",
    "RunOptions",
    "RunProgressEvent",
    "RuntimeCache",
    "Scope",
    "ScopeSpec",
    "TqdmProgressSink",
    "TransformResult",
    "TransformRuntime",
    "TransformScope",
    "bind_runtime",
    "current_runtime",
    "resolve_progress_sink",
    "resolve_value",
]
