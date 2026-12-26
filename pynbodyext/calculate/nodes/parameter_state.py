"""Detect in-place changes to declared scientific calculator parameters."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

from pynbodyext.calculate.params.fields import collect_param_specs
from pynbodyext.calculate.result._encoding import _canonical_payload, _Encoder, _encoding_scope
from pynbodyext.calculate.result.enums import BuiltinKinds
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


def parameters_changed(
    calculator: Any, *, require_portable: bool = True, _actual: CalculatorSignature | None = None
) -> bool:
    """Check each dependency once, allowing opaque local inputs only for execution."""
    return _checked_graph(calculator, require_portable=require_portable, actual=_actual) is None


@_encoding_scope()
def _checked_graph(
    calculator: Any, *, require_portable: bool, actual: CalculatorSignature | None = None
) -> tuple[int, bool] | None:
    """Return the unique node count and root dependency flag, or None for a changed recipe."""
    seen: set[int] = set()
    has_children = False
    pending = [calculator]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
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
        children = node.dependencies()
        if node is calculator:
            has_children = bool(children)
        pending.extend(children)
    return len(seen), has_children
