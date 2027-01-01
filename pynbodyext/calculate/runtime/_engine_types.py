"""Internal helper types for the evaluation engine.

These small, near-pure data holders and the ultra-minimal batch context live
apart from :class:`~pynbodyext.calculate.runtime.engine.EvalEngine` so the
engine module stays focused on orchestration.  They have no business logic and
no round-trip through the engine's collaborators; ``EvalEngine`` stores and
consumes them directly.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Generator

    from pynbodyext.calculate.result.enums import CachePolicy
    from pynbodyext.calculate.result.signature import CalculatorSignature
    from pynbodyext.calculate.runtime.engine import EvalEngine
    from pynbodyext.calculate.runtime.input import NodeInput
    from pynbodyext.calculate.runtime.options import RunOptions

from .context import _MutationState


@dataclass(slots=True)
class _EvaluationPlan:
    work: NodeInput
    stack_key: tuple[Any, ...]
    cache_key: tuple[Any, ...]
    observe: bool
    cacheable: bool
    errors_at_entry: int
    cache_policy: CachePolicy
    structured_signature: CalculatorSignature


@dataclass(slots=True)
class _NodeExecutionState:
    raw_value: Any = None
    public_value: Any = None


class _MinimalBatchContext:
    """Ultra-minimal execution context for per-batch evaluation.

    Used by the engine for calculator nodes that have **no** child calculator
    dependencies — i.e. no nested calculators in ``Param`` fields and no
    filter/transform wrappers.

    Mutating operations use a full context to record changes.
    """

    selection_recorder = None
    current_node = None

    __slots__ = ("sim", "sim_signature", "options", "engine", "mutation")

    def __init__(self, sim: Any, options: RunOptions, engine: EvalEngine) -> None:
        self.sim = sim
        self.sim_signature: tuple[()] = ()
        self.options = options
        self.engine = engine
        self.mutation = _MutationState()

    @contextmanager
    def phase(self, node: Any, phase_name: str) -> Generator[None, None, None]:
        yield

    def log(self, level: str, message: str, *, node_id: str | None = None, phase: str | None = None) -> None:
        pass

    @contextmanager
    def observe_node_access(self, node_result: Any, node: Any) -> Generator[None, None, None]:
        yield None
