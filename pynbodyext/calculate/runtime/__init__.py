"""Execution support helpers for calculator runtime contexts."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import RUNTIME as _RUNTIME
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from .cache import CacheEvent as CacheEvent, ExecutionValue as ExecutionValue, RuntimeCache as RuntimeCache
    from .context import ExecutionContext as ExecutionContext, LogEvent as LogEvent, resolve_value as resolve_value
    from .engine import EvalEngine as EvalEngine
    from .input import FilterResult as FilterResult, NodeInput as NodeInput, TransformResult as TransformResult
    from .options import RunOptions as RunOptions
    from .progress import (
        BasicProgressSink as BasicProgressSink,
        CompositeProgressSink as CompositeProgressSink,
        LoggerProgressSink as LoggerProgressSink,
        NodeProgressEvent as NodeProgressEvent,
        NullProgressSink as NullProgressSink,
        PhaseProgressEvent as PhaseProgressEvent,
        ProgressSink as ProgressSink,
        ProgressVerbosity as ProgressVerbosity,
        RunProgressEvent as RunProgressEvent,
        TqdmProgressSink as TqdmProgressSink,
        resolve_progress_sink as resolve_progress_sink,
    )
    from .runtime import (
        CalcRuntime as CalcRuntime,
        TransformRuntime as TransformRuntime,
        bind_runtime as bind_runtime,
        current_runtime as current_runtime,
    )
    from .scopes import Scope as Scope, ScopeSpec as ScopeSpec, TransformScope as TransformScope


def __getattr__(name: str) -> Any:
    """Resolve only the defining module of the requested public name."""
    return _lazy_export(globals(), _RUNTIME, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _RUNTIME.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_RUNTIME)
