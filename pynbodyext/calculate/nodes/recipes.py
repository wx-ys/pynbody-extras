"""Registered recipe reconstruction shared by calculator keys and ORM jobs."""

from __future__ import annotations

import json
import sys
from dataclasses import fields
from enum import Enum
from typing import Any

from pynbodyext import _assembly
from pynbodyext.calculate.interfaces import registered_signature_type, signature_type_name, signature_type_version
from pynbodyext.calculate.result.signature import CalculatorSignature, calculator_from_signature
from pynbodyext.calculate.runtime.options import RunOptions

from .base import CalculatorBase
from .parameter_state import parameters_changed

_KEY_PREFIX = "pe1:"
_CLASS_NODES = frozenset({"dataclass", "generic", "pipeline", "transform_chain"})


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON field {key!r}")
        data[key] = value
    return data


def _invalid_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant {value!r} is not supported")


def json_object(text: str) -> dict[str, Any]:
    if type(text) is not str:
        raise TypeError("recipe and job JSON must be built-in strings")
    data = json.loads(text, object_pairs_hook=_unique_fields, parse_constant=_invalid_constant)
    if type(data) is not dict:
        raise ValueError("recipe and job JSON require objects")
    return data


def _trusted_payload(value: Any, trusted_types: dict[str, type], *, initial: bool = True) -> None:
    """Check the entire graph before any decoder can invoke a constructor.

    The general signature decoder has import fallbacks for calculator and enum
    classes. Portable recipes accept only explicit registered calculator names/aliases and
    already loaded Enum classes, so those fallbacks cannot load manifest types.
    Checking the registry narrows portable reconstruction without
    changing general signature reconstruction or importing calculator plugins.
    Incoming names must be explicitly registered. Rebuilt canonical names may
    refer only to the types already vetted in that complete incoming graph.
    """
    if isinstance(value, list):
        for item in value:
            _trusted_payload(item, trusted_types, initial=initial)
    elif isinstance(value, dict):
        if "payload" in value:
            for flag in ("stable", "constructible"):
                if flag in value and (type(value[flag]) is not bool or not value[flag]):
                    raise ValueError("recipe signatures must be stable and constructible with boolean flags")
        if value.get("node") in _CLASS_NODES:
            name = value.get("class")
            if type(name) is not str:
                raise ValueError("calculator type must name an explicitly registered class")
            candidate = registered_signature_type(name) if initial else trusted_types.get(name)
            if candidate is None:
                raise ValueError(
                    f"calculator type {name!r} is not explicitly registered or already vetted; import project code first"
                )
            if initial:
                for trusted_name in (name, signature_type_name(candidate)):
                    previous = trusted_types.get(trusted_name)
                    if previous is not None and previous is not candidate:
                        raise ValueError(f"ambiguous trusted calculator name {trusted_name!r}")
                    trusted_types[trusted_name] = candidate
            version = value.get("version", 0)
            current = signature_type_version(candidate)
            if type(version) is not int or version != current:
                raise ValueError(f"calculator {name!r} signature version {version!r} differs from current {current}")
            validator = getattr(candidate, "_validate_recipe_init", None)
            if validator is not None:
                validator(value.get("init", {}))
        if value.get("type") == "enum":
            name = value.get("class")
            module_name, _, attribute = name.rpartition(".") if type(name) is str else ("", "", "")
            module = sys.modules.get(module_name)
            candidate = vars(module).get(attribute) if module is not None else None
            if not isinstance(candidate, type) or not issubclass(candidate, Enum):
                raise ValueError(f"recipe enum {name!r} is not an already loaded enum class")
        for item in value.values():
            _trusted_payload(item, trusted_types, initial=initial)


def validate_recipe_types(signature: CalculatorSignature) -> None:
    """Check a frozen recipe without constructing its nodes or importing plugins."""
    _trusted_payload(signature.as_dict(full=True), {})


def _recipe_payload(value: Any, trusted_types: dict[str, type]) -> Any:
    """Normalize registered aliases, retaining every scientific parameter.

    Version zero is normally omitted by the encoder; an explicit zero is the
    same version. CalculatorSignature's canonical hashing also makes integral
    floats equivalent to integers while keeping booleans distinct.
    """
    if isinstance(value, list):
        return [_recipe_payload(item, trusted_types) for item in value]
    if isinstance(value, dict):
        result = {key: _recipe_payload(item, trusted_types) for key, item in value.items()}
        if value.get("node") in _CLASS_NODES:
            result["class"] = signature_type_name(trusted_types[value["class"]])
            if result.get("version", 0) == 0:
                result.pop("version", None)
        return result
    return value


def check_default_options(calculator: CalculatorBase) -> None:
    """Reject graph options that signatures would otherwise silently discard."""
    defaults = RunOptions()
    seen: set[int] = set()
    pending = [calculator]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        options = node.default_options
        if type(options) is not RunOptions or any(
            type(getattr(options, field.name)) is not type(getattr(defaults, field.name))
            or getattr(options, field.name) != getattr(defaults, field.name)
            for field in fields(defaults)
        ):
            raise ValueError("portable recipes support only default RunOptions on every calculator")
        pending.extend(node.dependencies())


def rebuild_recipe(data: dict[str, Any]) -> CalculatorBase:
    """Reconstruct only a registered graph with unchanged scientific identity."""
    # Bootstrap package-owned calculator classes before validation, never
    # import a module path from the incoming recipe. Reading keys needs none.
    _assembly.ensure("properties")
    _assembly.ensure("postprocessors")
    trusted_types: dict[str, type] = {}
    _trusted_payload(data, trusted_types)
    signature = CalculatorSignature.from_dict(data)
    if not signature.stable or not signature.constructible:
        raise ValueError("calculator signature must be stable and constructible")
    calculator = calculator_from_signature(signature)
    if not isinstance(calculator, CalculatorBase):
        raise TypeError("recipe must reconstruct a CalculatorBase")
    check_default_options(calculator)
    rebuilt = calculator.to_signature()
    if not rebuilt.stable or not rebuilt.constructible:
        raise ValueError("rebuilt calculator must be stable and constructible")
    _trusted_payload(rebuilt.as_dict(full=True), trusted_types, initial=False)
    expected_key = CalculatorSignature(payload=_recipe_payload(signature.payload, trusted_types)).hash
    rebuilt_key = CalculatorSignature(payload=_recipe_payload(rebuilt.payload, trusted_types)).hash
    if expected_key != rebuilt_key:
        raise ValueError("reconstructed recipe identity differs from its signature")
    return calculator


def _compact(value: Any) -> Any:
    """Shorten ordinary built-in constructors and scopes, leaving other nodes explicit."""
    if isinstance(value, list):
        return [_compact(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("node") == "dataclass" and "class" in value and value.keys() <= {"node", "class", "init"}:
        name = value["class"]
        if name.startswith("pynbodyext."):
            return {"@" + name.removeprefix("pynbodyext."): _compact(value.get("init", {}))}
    result = {key: _compact(item) for key, item in value.items()}
    if result.get("node") == "scoped" and any(k.startswith("@") for k in result.get("base", {})):
        return {**result["base"], **result["scope"]}
    return result


def _expand(value: Any) -> Any:
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: _expand(item) for key, item in value.items()}
    names = [key for key in result if key.startswith("@")]
    if not names:
        return result
    if len(names) != 1 or not isinstance(result[names[0]], dict):
        raise ValueError("invalid constructor in signature key")
    name = names[0]
    base: dict[str, Any] = {"node": "dataclass", "class": "pynbodyext." + name[1:]}
    if init := result.pop(name):
        base["init"] = init
    return {"node": "scoped", "base": base, "scope": result} if result else base


def signature_key(calculator: CalculatorBase) -> str:
    """Render the same canonical scientific identity used by the store."""
    signature = calculator.to_signature()
    if not signature.constructible or not signature.stable:
        paths = signature.non_constructible_paths or signature.unstable_paths
        raise ValueError(f"cannot create a portable signature key at {', '.join(paths) or 'root'}")
    check_default_options(calculator)
    validate_recipe_types(signature)
    if parameters_changed(calculator):
        raise ValueError("calculator parameters have changed since construction")
    compact = _compact(signature.identity())
    return _KEY_PREFIX + json.dumps(compact, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def signature_from_key(key: str) -> CalculatorSignature:
    """Read the identity for metadata lookup without importing or constructing a calculator."""
    if not isinstance(key, str) or not key.startswith(_KEY_PREFIX):
        raise ValueError(f"expected a signature key starting with {_KEY_PREFIX!r}")
    try:
        payload = _expand(json_object(key[len(_KEY_PREFIX) :]))
        if not isinstance(payload, dict) or not isinstance(payload.get("node"), str):
            raise ValueError("signature key requires a calculator node")
        return CalculatorSignature.from_dict({"payload": payload})
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"invalid signature key: {exc}") from exc


def from_key(key: str) -> CalculatorBase:
    """Apply the same checks as job replay before executing registered constructors."""
    signature = signature_from_key(key)
    try:
        return rebuild_recipe(signature.as_dict(full=True))
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"invalid signature key: {exc}") from exc
