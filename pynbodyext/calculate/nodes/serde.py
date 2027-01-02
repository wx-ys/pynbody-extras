"""Which node kinds a signature can carry, and how each one rebuilds.

The result layer owns the signature container, hashing, JSON and value codecs.  *This* module owns
the half that knows the node classes — the kind table, how an object is recognised
as a kind, and how a payload becomes a calculator again — and installs it through
:mod:`pynbodyext.calculate.interfaces`.

The split is what keeps ``result`` (a layer *below* ``nodes``) from importing the
node layer: the lower module asks the registry instead of reaching up.  See
``tests/test_layering_contract.py``.
"""

from __future__ import annotations

import warnings
from dataclasses import is_dataclass
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.interfaces import (
    _register_builtin_calculator_layer,
    resolve_signature_type,
    signature_type_name,
    signature_type_version,
)
from pynbodyext.calculate.result._encoding import (
    _encode_init_entries,
    _Encoded,
    _Encoder,
    _encodings,
    _merge_encoded,
    _session_token,
    _sort_encoded_commutative,
)
from pynbodyext.calculate.result.enums import BuiltinKinds, RevertPolicy
from pynbodyext.calculate.result.exceptions import CycleError
from pynbodyext.calculate.result.signature import CalculatorSignature, _decode_value, _pipeline_output_values

if TYPE_CHECKING:
    from collections.abc import Mapping


def _is_calculator(value: Any) -> bool:
    """Whether *value* is a calculator node."""
    from .base import CalculatorBase

    return isinstance(value, CalculatorBase)


def _class_identity(calculator: Any) -> dict[str, Any]:
    """The ``class`` (and ``version``, when declared) entries of a payload.

    ``class`` is the class's signature name (:func:`signature_type_name`), so a
    class that declares ``signature_name`` keeps its key when its module moves;
    ``version`` is present only when the class declares a non-zero
    ``signature_version``, so declaring none leaves existing keys alone.
    """
    identity: dict[str, Any] = {"class": signature_type_name(calculator)}
    version = signature_type_version(calculator)
    if version:
        identity["version"] = version
    return identity


def _resolve_class(payload: dict[str, Any]) -> Any:
    """The class a payload names, warning when it was recorded at another version.

    The class is rebuilt either way — the parameters still apply — but it is the
    current algorithm that will run, and its signature (hence key) differs from
    the recorded one.
    """
    cls = resolve_signature_type(str(payload["class"]))
    recorded = int(payload.get("version", 0))
    current = signature_type_version(cls)
    if recorded != current:
        warnings.warn(
            f"{payload['class']} was recorded at signature_version {recorded}; rebuilding it at version "
            f"{current}, which computes with the current code and has a different signature",
            UserWarning,
            stacklevel=4,
        )
    return cls


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


def _transform_state(calculator: Any, inline_bytes: int, path: str) -> tuple[dict[str, Any] | None, list[_Encoded]]:
    from .transforms import TransformBase

    if not isinstance(calculator, TransformBase):
        return None, []

    state: dict[str, Any] = {}
    children: list[_Encoded] = []
    if calculator.revert_policy != RevertPolicy.ALWAYS:
        rp = _Encoder.encode_value(calculator.revert_policy, f"{path}.revert_policy", inline_bytes)
        state["revert_policy"] = rp.value
        children.append(rp)
    if calculator.measure_filter is not None:
        mf = _Encoder.encode_value(calculator.measure_filter, f"{path}.measure_filter", inline_bytes)
        state["measure_filter"] = mf.value
        children.append(mf)
    return state or None, children


def _encode_scope(scope: Any, path: str, inline_bytes: int) -> _Encoded:
    transforms = [
        _Encoder.encode_calculator_value(t, f"{path}.transforms[{idx}]", inline_bytes)
        for idx, t in enumerate(scope.transforms)
    ]
    children: list[_Encoded] = [*transforms]
    payload: dict[str, Any] = {}
    if transforms:
        payload["transforms"] = [item.value for item in transforms]
    if scope.filter is not None:
        fe = _Encoder.encode_calculator_value(scope.filter, f"{path}.filter", inline_bytes)
        payload["filter"] = fe.value
        children.append(fe)
    if scope.revert_policy != RevertPolicy.ALWAYS:
        payload["revert_policy"] = scope.revert_policy.value
    return _merge_encoded(payload, children)


def _encode_dataclass(calculator: Any, path: str, inline_bytes: int) -> _Encoded:
    """Encode a dataclass-based calculator."""
    ts, children = _transform_state(calculator, inline_bytes, path)
    init_entries = _encode_init_entries(calculator, path, inline_bytes)
    init_payload: dict[str, Any] = {name: enc.value for name, enc in init_entries}
    children.extend(enc for _, enc in init_entries)
    payload: dict[str, Any] = {"node": "dataclass", **_class_identity(calculator)}
    if init_payload:
        payload["init"] = init_payload
    if ts is not None:
        payload["transform"] = ts
    return _merge_encoded(payload, children)


def _encode_outputs(
    outputs: Mapping[str, Any], path: str, inline_bytes: int, *, output_names: dict[int, str] | None = None
) -> _Encoded:
    entries: list[dict[str, Any]] = []
    children: list[_Encoded] = []
    first_name: dict[str, str] = {}
    for key, child in outputs.items():
        if output_names is not None and id(child) in output_names:
            entries.append({"key": key, "same_as": output_names[id(child)]})
            continue
        encoded = _Encoder.encode_calculator_value(child, f"{path}.outputs[{key!r}]", inline_bytes)
        children.append(encoded)
        if output_names is not None:
            name = first_name.setdefault(CalculatorSignature(payload=encoded.value).hash, key)
            output_names[id(child)] = name
            if name != key:
                entries.append({"key": key, "same_as": name})
                continue
        entries.append({"key": key, "value": encoded.value})
    return _merge_encoded(entries, children)


_ORDERED_METHODS = frozenset({"add", "mul", "clip", "eq", "ne"})


def _encode_operation(calculator: Any, path: str, inline_bytes: int) -> _Encoded:
    operands = [
        _Encoder.encode_calculator_value(op, f"{path}.operands[{i}]", inline_bytes)
        for i, op in enumerate(calculator.operands)
    ]
    operation: dict[str, Any] = {
        "node": "op_property",
        "op_name": calculator.op_name,
        "operands": [e.value for e in operands],
    }
    return _merge_encoded(operation, operands)


def _can_reorder_filter(calculator: Any, payload: dict[str, Any]) -> bool:
    """Only explicitly read-only predicates with literal parameters commute."""
    # Require a declaration on the concrete class. A subclass can override its
    # execution, and a scope or a dynamic argument can change the input frame.
    return (
        payload.get("node") == "dataclass"
        and vars(type(calculator)).get("_static_mask_is_read_only") is True
        and all(type(value) in (int, float, str) for value in payload.get("init", {}).values())
    )


def _encode_binary_filter(calculator: Any, op: str, path: str, inline_bytes: int) -> _Encoded:
    left = _Encoder.encode_calculator_value(calculator.left, f"{path}.left", inline_bytes)
    right = _Encoder.encode_calculator_value(calculator.right, f"{path}.right", inline_bytes)
    operation: dict[str, Any] = {"node": "filter_op", "op": op}
    if _can_reorder_filter(calculator.left, left.value) and _can_reorder_filter(calculator.right, right.value):
        left, right = _sort_encoded_commutative([left, right])
    else:
        # Even the already-sorted order needs a new key. Its old version
        # could hold the result of executing the operands in reverse.
        operation["order_version"] = 1
    operation.update(left=left.value, right=right.value)
    return _merge_encoded(operation, [left, right])


def _encode_special(calculator: Any, path: str, inline_bytes: int) -> _Encoded | None:
    """Encode known special calculator types; returns None for unknown types."""
    from .base import CombinedCalculator
    from .expr import CalculatorValueProperty, ConstantProperty, LambdaProperty, OpProperty
    from .filters import AndFilter, NotFilter, OrFilter
    from .pipeline import Pipeline
    from .transforms import TransformChain

    encoded: _Encoded | None = None

    if isinstance(calculator, Pipeline) and type(calculator).__init__ is Pipeline.__init__:
        if type(calculator) is not Pipeline:
            return _encode_generic(calculator, path, inline_bytes, pipeline_outputs=calculator.outputs)
        # Output names are part of what a pipeline computes (they key its value
        # dict), so they are identity; the pipeline's own ``name`` is a label and
        # is not, like every other node's.  Order is kept: it is the order of
        # the returned dict.
        outputs = _encode_outputs(calculator.outputs, path, inline_bytes)
        pipeline_payload = {"node": "pipeline", **_class_identity(calculator), "outputs": outputs.value}
        encoded = _merge_encoded(pipeline_payload, [outputs])

    elif type(calculator) is CombinedCalculator:
        items = [
            _Encoder.encode_calculator_value(item, f"{path}.items[{i}]", inline_bytes)
            for i, item in enumerate(calculator.items)
        ]
        encoded = _merge_encoded({"node": "combined", "items": [e.value for e in items]}, items)

    elif isinstance(calculator, TransformChain):
        ts, ts_children = _transform_state(calculator, inline_bytes, path)
        transforms = [
            _Encoder.encode_calculator_value(t, f"{path}.transforms[{i}]", inline_bytes)
            for i, t in enumerate(calculator.transforms)
        ]
        payload: dict[str, Any] = {
            "node": "transform_chain",
            **_class_identity(calculator),
            "transforms": [e.value for e in transforms],
        }
        if ts is not None:
            payload["transform"] = ts
        encoded = _merge_encoded(payload, [*ts_children, *transforms])

    elif type(calculator) in (AndFilter, OrFilter):
        op = "and" if isinstance(calculator, AndFilter) else "or"
        encoded = _encode_binary_filter(calculator, op, path, inline_bytes)

    elif type(calculator) is NotFilter:
        child = _Encoder.encode_calculator_value(calculator.child, f"{path}.child", inline_bytes)
        encoded = _merge_encoded({"node": "filter_op", "op": "not", "child": child.value}, [child])

    elif type(calculator) is ConstantProperty:
        v = _Encoder.encode_value(calculator._value, f"{path}.value", inline_bytes, owner=calculator)
        constant = {"node": "constant_property", "value": v.value}
        if type(v.value) in (int, float):
            constant["number_type"] = type(v.value).__name__
        encoded = _merge_encoded(constant, [v])

    elif type(calculator) is CalculatorValueProperty:
        nested = _Encoder.encode_calculator_value(calculator.calculator, f"{path}.calculator", inline_bytes)
        encoded = _merge_encoded({"node": "calculator_value_property", "calculator": nested.value}, [nested])

    elif type(calculator) is OpProperty:
        encoded = _encode_operation(calculator, path, inline_bytes)

    elif isinstance(calculator, LambdaProperty):
        try:
            token = _session_token(calculator._func)
        except TypeError:
            # Some built-in callable types cannot be weakly referenced.
            token = _session_token(calculator)
        payload = {"node": "lambda_property", **_class_identity(calculator), "func_token": token}
        encoded = _Encoded(payload, constructible=False, paths=(f"{path}.func",), unstable=(f"{path}.func",))

    return encoded


def _encode_generic(
    calculator: Any, path: str, inline_bytes: int, *, pipeline_outputs: Mapping[str, Any] | None = None
) -> _Encoded:
    """Encode a generic (non-dataclass, non-special) calculator."""
    payload_items = calculator.signature_payload()
    children: list[_Encoded] = []
    identity: dict[str, Any] = {}
    payload: dict[str, Any] = {"node": "generic", **_class_identity(calculator), "identity": identity}
    output_names: dict[int, str] | None = None
    if pipeline_outputs is not None:
        # Encode the ordered children once. Constructor state may refer back to
        # the same child through an arbitrary nesting of mappings or sequences.
        output_names = {}
        outputs = _encode_outputs(pipeline_outputs, path, inline_bytes, output_names=output_names)
        payload["outputs"] = outputs.value
        children.append(outputs)
    opaque = payload_items is None
    if opaque:
        # No declared identity: fall back to the object itself, which keeps two
        # such nodes apart within a run but means nothing in another session.
        identity["opaque_id"] = _session_token(calculator)
    else:
        for key, value in payload_items.items():
            # A custom hook may carry its constructor's output mapping in any
            # nested field. Its order is observable when the Pipeline runs.
            enc = _Encoder.encode_value(
                value, f"{path}.identity.{key}", inline_bytes, output_names=output_names, owner=calculator
            )
            identity[key] = enc.value
            children.append(enc)
    deps = [
        _Encoder.encode_calculator_value(dep, f"{path}.deps[{i}]", inline_bytes)
        for i, dep in enumerate(calculator.dependencies())
        if output_names is None or id(dep) not in output_names
    ]
    children.extend(deps)
    ts, ts_children = _transform_state(calculator, inline_bytes, path)
    children.extend(ts_children)
    if deps:
        payload["deps"] = [e.value for e in deps]
    if ts is not None:
        payload["transform"] = ts
    merged = _merge_encoded(payload, children)
    unstable = (*merged.unstable, path) if opaque else merged.unstable
    # Rebuildable when the class says how: ``from_signature_payload`` is the
    # inverse of ``signature_payload``.  The deps are encoded for identity only;
    # a node derives them from its own state again when rebuilt.
    rebuildable = not opaque and callable(getattr(type(calculator), "from_signature_payload", None))
    paths = merged.paths if rebuildable else (*merged.paths, path)
    return _Encoded(merged.value, constructible=rebuildable and merged.constructible, paths=paths, unstable=unstable)


def encode_calculator(
    calculator: Any, *, path: str = "calculator", inline_array_bytes: int = 128
) -> tuple[Any, bool, tuple[str, ...], tuple[str, ...]]:
    """Encode *calculator* as ``(payload, constructible, non_constructible_paths, unstable_paths)``."""
    if not _is_calculator(calculator):
        raise TypeError(f"expected CalculatorBase, got {type(calculator)!r}")

    memo = _encodings.get()
    if memo is not None:
        previous = memo.get((id(calculator), inline_array_bytes))
        if previous is not None:
            _, prefix, item = previous
            if item is None:
                raise CycleError(f"Cycle in calculator signature from {path} to {prefix}")
            # Payloads belong to nodes, diagnostics belong to each occurrence.
            paths = tuple(path + p[len(prefix) :] for p in item.paths)
            unstable = tuple(path + p[len(prefix) :] for p in item.unstable)
            return item.value, item.constructible, paths, unstable

    key = (id(calculator), inline_array_bytes)
    if memo is not None:
        memo[key] = calculator, path, None
    try:
        encoded = _encode_node(calculator, path, inline_array_bytes)
    except BaseException:
        if memo is not None:
            memo.pop(key, None)
        raise
    if memo is not None:
        memo[key] = calculator, path, encoded
    return encoded.value, encoded.constructible, encoded.paths, encoded.unstable


def _encode_node(calculator: Any, path: str, inline_array_bytes: int) -> _Encoded:
    encoded = _encode_special(calculator, path, inline_array_bytes)
    if encoded is None:
        if is_dataclass(calculator):
            encoded = _encode_dataclass(calculator, path, inline_array_bytes)
        else:
            encoded = _encode_generic(calculator, path, inline_array_bytes)

    # The output-scope lifetime changes what descendants measure. Version it
    # independently of the recipe class's own signature_version, including
    # Pipeline subclasses encoded through custom constructors or payload hooks.
    encoded.value.update(_method_versions(encoded.value["node"], calculator))

    # A non-empty scope on a calculator must be part of its identity so a scoped
    # clone gets a different cache key than the unscoped one.
    scope_spec = getattr(calculator, "scope", None)
    if scope_spec is not None and not scope_spec.is_empty:
        scope_e = _encode_scope(scope_spec, f"{path}.scope", inline_array_bytes)
        encoded = _merge_encoded({"node": "scoped", "base": encoded.value, "scope": scope_e.value}, [encoded, scope_e])
        # Version execution, leaving the declared scope searchable across versions.
        encoded.value.update(_method_versions("scoped", calculator))

    return encoded


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------


def _decode_scoped(payload: dict[str, Any]) -> Any:
    """Decode a plain calculator wrapped with a scope (see ``encode_calculator``)."""
    base = _decode_value(payload["base"])
    base.scope = _decode_scope(payload["scope"])
    return base


def _decode_generic(payload: dict[str, Any]) -> Any:
    """Rebuild a hand-written node through its ``from_signature_payload`` classmethod."""
    cls = _resolve_class(payload)
    rebuild = getattr(cls, "from_signature_payload", None)
    if not callable(rebuild) or "opaque_id" in payload.get("identity", {}):
        raise ValueError(f"cannot reconstruct {payload['class']}: it defines no from_signature_payload()")
    outputs = _pipeline_output_values(payload, _decode_value) if "outputs" in payload else None
    identity = {
        key: _decode_value(_resolve_output_refs(value, outputs) if outputs is not None else value)
        for key, value in payload.get("identity", {}).items()
    }
    rebuilt = _apply_transform_state(rebuild(identity), payload.get("transform"))
    if outputs is not None:
        from .pipeline import Pipeline

        if (
            not isinstance(rebuilt, Pipeline)
            or list(rebuilt.outputs) != list(outputs)
            or not all(
                rebuilt.outputs[name] is child
                or rebuilt.outputs[name].to_signature().same_identity(child.to_signature())
                for name, child in outputs.items()
            )
        ):
            raise ValueError(
                f"cannot reconstruct {payload['class']}: its hook did not restore the recorded ordered outputs"
            )
    return rebuilt


def _resolve_output_refs(value: Any, outputs: Mapping[str, Any]) -> Any:
    """Resolve local references in one hook's parameters. Nested nodes own their outputs."""
    if isinstance(value, list):
        return [_resolve_output_refs(item, outputs) for item in value]
    if isinstance(value, dict) and "node" not in value:
        if value.get("type") == "pipeline_output":
            return outputs[value["key"]]
        return {key: _resolve_output_refs(item, outputs) for key, item in value.items()}
    return value


def _decode_pipeline(payload: dict[str, Any]) -> Any:
    from .pipeline import Pipeline

    cls = _resolve_class(payload)
    # Support classes registered as Pipeline subclasses.
    if not isinstance(cls, type) or not issubclass(cls, Pipeline):
        raise ValueError(f"pipeline signature requires a Pipeline class, got {payload['class']!r}")
    return cls(_pipeline_output_values(payload, _decode_value))


def _decode_combined(payload: dict[str, Any]) -> Any:
    from .base import CombinedCalculator

    return CombinedCalculator(*(_decode_value(item) for item in payload["items"]))


def _decode_transform_chain(payload: dict[str, Any]) -> Any:
    cls = _resolve_class(payload)
    return _apply_transform_state(
        cls(*(_decode_value(item) for item in payload["transforms"])), payload.get("transform")
    )


def _decode_filter_op(payload: dict[str, Any]) -> Any:
    from .filters import AndFilter, NotFilter, OrFilter

    op = payload["op"]
    if "order_version" in payload:
        version = payload["order_version"]
        if op not in ("and", "or") or type(version) is not int or version != 1:
            raise ValueError(f"unsupported Boolean filter order_version: {version!r}")
    if op in ("and", "or"):
        left, right = _decode_value(payload["left"]), _decode_value(payload["right"])
        if "order_version" not in payload and not (
            _can_reorder_filter(left, payload["left"]) and _can_reorder_filter(right, payload["right"])
        ):
            warnings.warn(
                "Historical Boolean filter did not retain the original operand order. "
                "Replaying its stored order can change the selected particles.",
                UserWarning,
                stacklevel=4,
            )
        return AndFilter(left, right) if op == "and" else OrFilter(left, right)
    if op == "not":
        return NotFilter(_decode_value(payload["child"]))
    raise ValueError(f"unsupported filter op: {op!r}")


def _decode_constant_property(payload: dict[str, Any]) -> Any:
    from .expr import ConstantProperty

    value = _decode_value(payload["value"])
    if "number_type" in payload and (type(value) not in (int, float) or payload["number_type"] != type(value).__name__):
        raise ValueError("constant number_type disagrees with its value")
    return ConstantProperty(value)


def _decode_calculator_value_property(payload: dict[str, Any]) -> Any:
    from .expr import CalculatorValueProperty

    return CalculatorValueProperty(_decode_value(payload["calculator"]))


def _decode_op_property(payload: dict[str, Any]) -> Any:
    from .expr import OpProperty

    return OpProperty(payload["op_name"], [_decode_value(item) for item in payload["operands"]])


def _decode_scope(payload: dict[str, Any]) -> Any:
    from pynbodyext.calculate.runtime.scopes import ScopeSpec

    transforms = tuple(_decode_value(item) for item in payload.get("transforms", ()))
    filter_node = _decode_value(payload["filter"]) if "filter" in payload else None
    revert_policy = RevertPolicy(payload.get("revert_policy", RevertPolicy.ALWAYS.value))
    return ScopeSpec(transforms=transforms, filter=filter_node, revert_policy=revert_policy)


def _apply_transform_state(calculator: Any, payload: dict[str, Any] | None) -> Any:
    if payload is not None:
        if "revert_policy" in payload:
            calculator.revert_policy = _decode_value(payload["revert_policy"])
        if "measure_filter" in payload:
            calculator.measure_filter = _decode_value(payload["measure_filter"])
    return calculator


def _decode_dataclass(payload: dict[str, Any]) -> Any:
    """Decode a dataclass calculator payload."""
    cls = _resolve_class(payload)
    values = {name: _decode_value(enc) for name, enc in payload.get("init", {}).items()}
    return _apply_transform_state(cls(**values), payload.get("transform"))


_SPECIAL_DECODERS: dict[str, Any] = {
    "dataclass": _decode_dataclass,
    "generic": _decode_generic,
    "pipeline": _decode_pipeline,
    "scoped": _decode_scoped,
    "combined": _decode_combined,
    "transform_chain": _decode_transform_chain,
    "filter_op": _decode_filter_op,
    "constant_property": _decode_constant_property,
    "calculator_value_property": _decode_calculator_value_property,
    "op_property": _decode_op_property,
}


# Branches and reversible measurement scopes share the array detachment step.
_FRAME_VERSION = 2


def _method_versions(kind: str, node: Any) -> dict[str, int]:
    """Declare execution methods once for both signing and replay."""
    expected: dict[str, Any] = {}
    if kind == "scoped":
        if node.scope.should_revert and any(step._requires_frame() for step in node.scope.transforms):
            expected["measurement_scope_version"] = _FRAME_VERSION
    else:
        if kind == "op_property" and node.op_name in _ORDERED_METHODS:
            expected["arithmetic_version"] = 1
        if kind == "dataclass" and node.kind == BuiltinKinds.BINND:
            version = getattr(node, "_bin_query_version", None)
            if version is not None:
                expected["bin_query_version"] = version
        if node._manages_output_scopes:
            expected["branch_scope_version"] = _FRAME_VERSION
        if node._owns_transform_inputs():
            expected["measurement_scope_version"] = _FRAME_VERSION
    return expected


def _check_methods(payload: dict[str, Any], node: Any) -> None:
    """Expose a method change even for reconstruction outside the strict recipe API."""
    kind = payload["node"]
    expected = _method_versions(kind, node)
    for name in ("arithmetic_version", "branch_scope_version", "measurement_scope_version", "bin_query_version"):
        if name in payload:
            recorded = payload[name]
            if type(recorded) is not int or recorded != expected.get(name):
                raise ValueError(f"unsupported {name} {recorded!r} for {kind}, current version is {expected.get(name)}")
        elif name in expected:
            warnings.warn(
                f"Historical {kind} lacks {name}. Rebuilding with current version {expected[name]} can change results.",
                UserWarning,
                stacklevel=4,
            )


def decode_calculator(payload: dict[str, Any]) -> Any:
    """Rebuild a calculator from its signature payload."""
    kind = payload["node"]
    if kind == "lambda_property":
        raise ValueError("cannot reconstruct LambdaProperty from signature")
    handler = _SPECIAL_DECODERS.get(kind)
    if handler is None:
        raise ValueError(f"unsupported special calculator node: {kind!r}")
    node = handler(payload)
    _check_methods(payload, node)
    return node


_register_builtin_calculator_layer(encode=encode_calculator, decode=decode_calculator)
