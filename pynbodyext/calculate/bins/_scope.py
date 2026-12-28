"""Coordinate, selection, weight and per-bin calculations borrow one grid frame."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.result.enums import BuiltinKinds, EffectPolicy, RevertPolicy
from pynbodyext.calculate.runtime.engine import EvalEngine
from pynbodyext.calculate.runtime.options import RunOptions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pynbodyext.calculate.nodes.base import CalculatorBase
    from pynbodyext.calculate.runtime.context import ExecutionContext

_BATCH_RUN_OPTIONS = RunOptions(cache=False, progress=False, perf_time=False, perf_memory=False, observe=False)


def _walk(query: CalculatorBase) -> Iterator[CalculatorBase]:
    """Visit declared dependencies once, including nested scopes and transform chains."""
    seen: set[int] = set()
    pending = [query]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        yield node
        pending.extend(node.dependencies())


def uses_transform(query: CalculatorBase) -> bool:
    """Identify child recipes affected by isolated temporary frames."""
    return any(node.kind == BuiltinKinds.TRANSFORM for node in _walk(query))


def require_reversible(query: CalculatorBase) -> None:
    """Reject persistent changes before touching any shared particle rows."""
    for node in _walk(query):
        if not node.scope.should_revert or getattr(node, "revert_policy", None) == RevertPolicy.NEVER:
            raise ValueError("Bin calculations require reversible transforms. Apply permanent changes before binning.")
        if node.effect == EffectPolicy.MUTATING and (node is query or node.kind != BuiltinKinds.TRANSFORM):
            raise ValueError("Use a measurement with reversible transforms for bin calculations.")


def scoped_bin_calculator(query: CalculatorBase, parent: ExecutionContext | None) -> Callable[[Any], Any]:
    """Prepare a single engine and signature, isolating the frame of each invocation."""
    require_reversible(query)
    node_key = query.to_signature().cache_key()
    engine = parent.engine if parent is not None else EvalEngine()

    def run_one(subset: Any) -> Any:
        return engine.run_light(
            query, subset, _BATCH_RUN_OPTIONS, _precomputed_node_sig=node_key, _pipeline_parent=parent, _isolated=True
        )

    return run_one
