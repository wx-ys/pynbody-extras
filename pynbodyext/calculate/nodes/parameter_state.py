"""Detect in-place changes to declared scientific calculator parameters."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from pynbodyext.calculate.params.fields import collect_param_specs
from pynbodyext.calculate.result._encoding import _canonical_payload, _Encoder, _encoding_scope
from pynbodyext.calculate.result.enums import BuiltinKinds, CachePolicy, EffectPolicy, RecordPolicy
from pynbodyext.calculate.result.exceptions import CycleError
from pynbodyext.calculate.result.signature import CalculatorSignature, calculator_to_signature


def _state(value: Any) -> str | None:
    try:
        encoded = _Encoder.encode_value(value, "parameter", 0)
        if not encoded.unstable:
            return _canonical_payload(encoded.value)
    except Exception:  # noqa: BLE001
        # Calculators can use arbitrary normalized objects. Study
        # preflight must enforce the stricter identity contract at its boundary.
        return None
    return None


def remember_parameters(node: Any) -> None:
    """Capture the normalized fields, after any constructor conversions."""
    constructor_params = {field.name for field in fields(node) if field.init}
    node._normalized_parameter_state = {
        spec.name: _state(getattr(node, spec.name))
        for spec in collect_param_specs(type(node))
        if spec.signature and spec.name in constructor_params and hasattr(node, spec.name)
    }


def update_parameter(node: Any, name: str, value: Any) -> None:
    states = getattr(node, "_normalized_parameter_state", {})
    if name in states:
        node._normalized_parameter_state = {**states, name: _state(value)}


def parameters_changed(calculator: Any) -> bool:
    """Check each dependency once before producing a portable key."""
    return checked_graph(calculator, require_portable=True) is None


@dataclass(frozen=True, slots=True)
class CheckedGraph:
    count: int
    has_children: bool
    uncached: frozenset[int]
    requires_execution: bool

    def can_reuse_result(self, default_record_policy: RecordPolicy) -> bool:
        """A stored measurement cannot supply a fresh trace or perform writes."""
        return not self.requires_execution and default_record_policy != RecordPolicy.FULL


def _dependency_order(calculator: Any) -> list[tuple[Any, list[Any]]]:
    """Check the active path before signature encoding can recurse into a cycle."""
    ordered: list[tuple[Any, list[Any]]] = []
    active: set[int] = set()
    complete: set[int] = set()
    pending: list[tuple[Any, list[Any] | None]] = [(calculator, None)]
    while pending:
        node, children = pending.pop()
        key = id(node)
        if children is not None:
            active.remove(key)
            complete.add(key)
            ordered.append((node, children))
        elif key in active:
            raise CycleError(f"Cycle in declared dependencies at {type(node).__qualname__}")
        elif key not in complete:
            active.add(key)
            children = node.dependencies()
            pending.append((node, children))
            pending.extend((child, None) for child in reversed(children))
    return ordered


@_encoding_scope()
def checked_graph(
    calculator: Any, *, require_portable: bool, actual: CalculatorSignature | None = None
) -> CheckedGraph | None:
    """A parent hit must not skip an effect or a requested record."""
    ordered = _dependency_order(calculator)
    uncached: set[int] = set()
    requires_execution = False
    for node, children in ordered:
        # Stored values do not carry a complete execution tree. A fresh record
        # request is local to the call, even for the same scientific recipe.
        if node.name is not None or node.record_policy is not None:
            requires_execution = True
        if node.effect == EffectPolicy.MUTATING and node.kind != BuiltinKinds.TRANSFORM:
            requires_execution = True
            uncached.add(id(node))
        elif any(
            id(child) in uncached or child.name is not None or child.record_policy is not None
            or child.cache_policy == CachePolicy.NONE or not child.cacheable
            for child in children
        ):
            uncached.add(id(node))
        # Signing a parent encodes its children without filling their caches.
        # Validate the signed composition as well as the individual leaves.
        # A plain dataclass already has a snapshot of each normalized field.
        cached = getattr(node, "_signature_cache", None)
        if cached is not None and (
            cached.payload.get("node") not in (None, "dataclass")
            or node.kind == BuiltinKinds.TRANSFORM
            or not node.scope.is_empty
        ):
            live = actual if node is calculator and actual is not None else calculator_to_signature(node)
            if not cached.same_identity(live):
                return None
        for name, state in getattr(node, "_normalized_parameter_state", {}).items():
            if state is None and not require_portable:
                continue
            if state is None or not hasattr(node, name) or _state(getattr(node, name)) != state:
                return None
    return CheckedGraph(len(ordered), bool(ordered[-1][1]), frozenset(uncached), requires_execution)
