"""Encode calculator parameters and nested values for both persistence and display.

Node-specific payloads are supplied by the registered calculator layer.
This module has no dependency on signature containers or their renderers.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from functools import lru_cache
from threading import RLock
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from weakref import ReferenceType, ref

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.family import Family

from pynbodyext.calculate.interfaces import encode_calculator_payload, is_calculator_node
from pynbodyext.calculate.params.fields import captured_init_value, collect_param_specs
from pynbodyext.util._type import class_path
from pynbodyext.util.arrays import dtype_has_metadata, finite_number, split_cosmological_unit, unit_label_for_storage

if TYPE_CHECKING:
    from collections.abc import Iterator
    from dataclasses import Field

DEFAULT_INLINE_ARRAY_BYTES = 128

_session_tokens: dict[int, tuple[ReferenceType[Any], str]] = {}
_session_token_lock = RLock()


def _session_token(value: Any) -> str:
    """Identify a live object without retaining it or recycling its token."""
    address = id(value)

    def forget(reference: ReferenceType[Any]) -> None:
        with _session_token_lock:
            entry = _session_tokens.get(address)
            if entry is not None and entry[0] is reference:
                del _session_tokens[address]

    with _session_token_lock:
        entry = _session_tokens.get(address)
        if entry is None or entry[0]() is not value:
            entry = ref(value, forget), uuid4().hex
            _session_tokens[address] = entry
        return entry[1]


@dataclass(slots=True)
class _Encoded:
    value: Any
    constructible: bool = True
    #: parts that cannot be rebuilt
    paths: tuple[str, ...] = ()
    #: parts whose identity is only meaningful in this process
    unstable: tuple[str, ...] = ()


_encodings: ContextVar[dict[tuple[int, int], tuple[Any, str, _Encoded | None]] | None] = ContextVar(
    "_encodings", default=None
)


@contextmanager
def _encoding_scope() -> Iterator[None]:
    """Share completed children during a single signing or live graph check."""
    if _encodings.get() is not None:
        yield
        return
    token = _encodings.set({})
    try:
        yield
    finally:
        _encodings.reset(token)


def _merge_encoded(value: Any, children: list[_Encoded]) -> _Encoded:
    paths: list[str] = []
    unstable: list[str] = []
    constructible = True
    for child in children:
        if not child.constructible:
            constructible = False
        paths.extend(child.paths)
        unstable.extend(child.unstable)
    return _Encoded(value=value, constructible=constructible, paths=tuple(paths), unstable=tuple(unstable))


class _CalibratedArray(SimArray):
    """A detached SimArray with the original unit conversion factors, including on views."""

    def __array_finalize__(self, obj: Any) -> None:
        super().__array_finalize__(obj)
        self._calibration = getattr(obj, "_calibration", {})

    def conversion_context(self) -> dict[str, float]:
        # Pynbody updates the returned dictionary with per-call overrides.
        return self._calibration.copy() if self.sim is None else super().conversion_context()


@lru_cache(maxsize=128)
def _conversion_factors(label: str) -> tuple[str, ...]:
    """Reuse the exact dimensional projection for repeated units, never the live calibration."""
    _, a, h = split_cosmological_unit(units.Unit(label))
    return tuple(name for name, power in (("a", a), ("h", h)) if power)


def _calibration(factors: tuple[str, ...], context: dict[str, Any]) -> dict[str, float]:
    """Retain only factors occurring in the reduced unit, including fractional powers."""
    result = {}
    for name in factors:
        if name in context:
            number = finite_number(context[name], f"conversion factor {name}")
            if number <= 0:
                raise ValueError(f"conversion factor {name} must be positive")
            result[name] = number
    return result


def _mask_fill(value: np.ma.MaskedArray) -> Any:
    """Keep defaults implicit even when they lie outside the data type's range."""
    # The masked singleton is read-only and .fill_value would try to cache a default.
    if value is np.ma.masked:
        return None
    fill = value.fill_value
    return None if np.array_equal(fill, np.ma.default_fill_value(value)) else fill


def _array_units(value: np.ndarray) -> dict[str, Any]:
    """Share lossless unit metadata between parameter signatures and result values."""
    label = unit_label_for_storage(getattr(value, "units", None))
    if label is None:
        return {}
    metadata: dict[str, Any] = {"units": label}
    if factors := _conversion_factors(label):
        # Explicitly empty is different from legacy payloads which dropped these factors.
        context = value.conversion_context() if isinstance(value, SimArray) else {}
        metadata["conversion_context"] = _calibration(factors, context)
    return metadata


def _restore_sim_array(array: np.ndarray, payload: dict[str, Any]) -> SimArray:
    """Keep raw values and units. Never supply missing factors from another snapshot."""
    label = payload.get("units")
    # Historical signatures use pynbody's display token for an unlabelled
    # SimArray. It is not a parseable unit and differs from dimensionless 1.
    if label == str(units.NoUnit()):
        label = None
    factors = _conversion_factors(label) if label else ()
    if "conversion_context" not in payload:
        if factors:
            message = "Legacy cosmological array lacks a recorded conversion context."
            if payload.get("simarray"):
                raise ValueError(message + " Rebuild the parameter with its original calibration.")
            warnings.warn(message + " Supply the original factors for conversion.", RuntimeWarning, stacklevel=3)
        return SimArray(array, units=label)
    context = payload["conversion_context"]
    if not isinstance(context, dict) or not factors:
        raise ValueError("invalid array conversion context")
    if not context:
        return SimArray(array, units=label)
    calibration = _calibration(factors, context)
    if calibration.keys() != context.keys():
        raise ValueError("array conversion context does not match its units")
    restored = _CalibratedArray(array, units=label)
    restored._calibration = calibration
    return restored


def _scalar_from_array(array: np.ndarray) -> Any:
    """Decode an array scalar without dropping trailing NULs from fixed-width strings."""
    if not isinstance(array, np.ndarray) or array.shape != () or array.dtype.hasobject:
        raise ValueError("Expected a zero-dimensional array without objects.")
    dtype = array.dtype
    if dtype.kind == "U":
        return np.str_(array.item().ljust(dtype.itemsize // np.dtype("U1").itemsize, "\0"))
    if dtype.kind == "S":
        return np.bytes_(array.item().ljust(dtype.itemsize, b"\0"))
    return array[()]


def _extended_scalar(value: Any) -> dict[str, Any]:
    """Avoid platform-specific padding and float64 narrowing of long doubles."""
    parts = [np.format_float_scientific(value.real, unique=True, trim="-")]
    if np.iscomplexobj(value):
        parts.append(np.format_float_scientific(value.imag, unique=True, trim="-"))
    return {"parts": parts, "precision": int(np.finfo(value.dtype).nmant)}


def _restore_extended_scalar(payload: dict[str, Any]) -> Any:
    if payload["precision"] > np.finfo(np.longdouble).nmant:
        raise ValueError("This platform cannot preserve the stored scalar precision.")
    parts = np.asarray(payload["parts"], dtype=np.longdouble)
    if parts.shape == (1,):
        return parts[0]
    if parts.shape == (2,):
        return parts.view(np.clongdouble)[0]
    raise ValueError("Invalid extended precision scalar.")


def _non_constructible(value: Any, path: str, reason: str, owner: Any) -> _Encoded:
    """Separate unsupported values even if two objects have identical representations."""
    try:
        token = _session_token(value)
    except TypeError:
        # Builtins without weak references are bound to their owning recipe's lifetime.
        token = f"{_session_token(owner)}:{id(value)}" if owner is not None else str(id(value))
    payload = {"type": "unsupported", "class": class_path(value), "session_token": token, "reason": reason}
    return _Encoded(payload, constructible=False, paths=(path,), unstable=(path,))


def _canonical_payload(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _canonical_identity(value: Any) -> Any:
    """Normalize integral floats for ordinary parameters while retaining typed constants.

    A radius of 30 and 30.0 can share a key. Exponents with those values
    can select different NumPy operations. Preserve booleans in either case.
    """
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        if value.get("node") == "constant_property" and "number_type" in value:
            # An arithmetic constant determines NumPy promotion and integer overflow.
            return dict(value)
        return {key: _canonical_identity(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_identity(item) for item in value]
    return value


def _short_class_name(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _payload_sort_label(value: Any) -> str:
    if not isinstance(value, dict):
        return type(value).__name__
    node_type = value.get("node")
    if node_type == "calculator_value_property":
        return _payload_sort_label(value.get("calculator"))
    if node_type == "op_property":
        return f"OpProperty.{value.get('op_name', '')}"
    if node_type == "filter_op":
        return f"FilterOp.{value.get('op', '')}"
    if "class" in value:
        return _short_class_name(str(value["class"]))
    return str(node_type or value.get("type") or type(value).__name__)


def _payload_sort_key(value: Any) -> tuple[Any, ...]:
    # Literals precede non-constant calculators in commutative expressions.
    node = isinstance(value, dict) and "node" in value and value["node"] != "constant_property"
    return (node, _payload_sort_label(value).casefold(), _canonical_payload(value))


def _sort_encoded_commutative(items: list[_Encoded]) -> list[_Encoded]:
    return sorted(items, key=lambda item: _payload_sort_key(item.value))


def _object_array_element(value: Any, path: str, ancestors: frozenset[int]) -> Any:  # noqa: PLR0911
    """Encode one Python element for hashing, preserving its type and container boundaries."""
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is bytes:
        return ["bytes", value.hex()]
    if type(value) is float:
        return ["float", struct.pack("!d", value).hex()]
    if type(value) is complex:
        return ["complex", struct.pack("!dd", value.real, value.imag).hex()]
    if id(value) in ancestors:
        raise ValueError("recursive object array element")
    if type(value) in (list, tuple):
        ancestors = ancestors | {id(value)}
        return [class_path(value), [_object_array_element(item, path, ancestors) for item in value]]
    if type(value) is dict:
        ancestors = ancestors | {id(value)}
        return [
            "dict",
            [
                [_object_array_element(k, path, ancestors), _object_array_element(v, path, ancestors)]
                for k, v in value.items()
            ],
        ]
    if isinstance(value, (np.ndarray, np.generic)) and dtype_has_metadata(value.dtype):
        raise ValueError("object array element has dtype metadata")
    if isinstance(value, np.void) and value.dtype.hasobject:
        return [
            "record",
            str(value.dtype),
            [_object_array_element(value[k], path, ancestors) for k in value.dtype.names or ()],
        ]
    if isinstance(value, np.generic):
        return [class_path(value), str(value.dtype), value.tobytes().hex()]
    if type(value) in (np.ndarray, SimArray, _CalibratedArray):
        return _Encoder.array_payload(value, path, 0, ancestors=ancestors).value
    raise ValueError(f"cannot identify object array element of type {class_path(value)} at {path}")


# ---------------------------------------------------------------------------
# _Encoder — encodes Python objects into JSON-compatible payloads
# ---------------------------------------------------------------------------


class _Encoder:
    """Encodes Python *values* of a calculator graph into JSON-compatible payloads.

    All methods are static.  Calculator payloads themselves — which node kinds exist
    and how each is written — live in the layer that owns the classes,
    :mod:`pynbodyext.calculate.nodes.serde`, and reach this module through
    :func:`pynbodyext.calculate.interfaces.encode_calculator_payload`.
    """

    # ------------------------------------------------------------------
    # Value encoding
    # ------------------------------------------------------------------

    @staticmethod
    def array_payload(
        value: np.ndarray, path: str, inline_bytes: int, *, ancestors: frozenset[int] = frozenset()
    ) -> _Encoded:
        if isinstance(value, np.ma.MaskedArray):
            content = _Encoder.array_payload(value.data, path, inline_bytes, ancestors=ancestors)
            mask = _Encoder.encode_value(np.ma.getmask(value), path + ".mask", inline_bytes)
            encoded_fill = _Encoder.encode_value(_mask_fill(value), path + ".fill", inline_bytes)
            # Historical calculations could consume masked payloads as bare scalars.
            masked = dict(content.value, mask=mask.value, fill=encoded_fill.value, hard=bool(value.hardmask), mask_version=1)
            if masked["storage"] == "opaque":
                # .data creates a temporary view each time the recipe is signed.
                masked["session_token"] = _session_token(value)
            label = unit_label_for_storage(getattr(value, "units", None))
            if label is not None:
                masked["mask_units"] = label
            return _merge_encoded(masked, [content, mask, encoded_fill])
        array = np.asarray(value)
        base: dict[str, Any] = {
            "type": "array",
            "class": class_path(SimArray if type(value) is _CalibratedArray else value),
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "nbytes": int(array.nbytes),
            "simarray": isinstance(value, SimArray),
        }
        if isinstance(value, SimArray):
            base.update(_array_units(value) or {"units": str(value.units)})
            if (array.dtype.kind == "f" and array.dtype.itemsize < 8) or base.get("conversion_context"):
                base["conversion_version"] = 1
        buf = io.BytesIO()
        try:
            if getattr(type(value), "_needs_grid_identity", False):
                raise ValueError("a grid field requires axes and calibration to reconstruct its measurement")
            if dtype_has_metadata(array.dtype):
                raise ValueError("array dtype metadata cannot be saved losslessly")
            if array.dtype.hasobject:
                if type(value) not in (np.ndarray, SimArray, _CalibratedArray):
                    raise ValueError("object array subclass or dtype metadata")
                digest = hashlib.sha256()
                ancestors = ancestors | {id(value)}
                for item in array.flat:
                    digest.update(_canonical_payload(_object_array_element(item, path, ancestors)).encode("utf-8"))
                    digest.update(b"\n")
                base.update(storage="object_hash", sha256=digest.hexdigest())
                return _Encoded(base, constructible=False, paths=(path,), unstable=(path,))
            np.save(buf, array, allow_pickle=False)
        except (TypeError, ValueError, NotImplementedError, RecursionError):
            # A manual calculation can still use the array. Distinct arrays with
            # opaque elements or layouts must never share a transient store key.
            base.update(storage="opaque", session_token=_session_token(value))
            return _Encoded(base, constructible=False, paths=(path,), unstable=(path,))
        data = buf.getvalue()
        base["sha256"] = hashlib.sha256(data).hexdigest()
        if array.nbytes <= inline_bytes:
            base["storage"] = "inline"
            base["data"] = base64.b64encode(data).decode("ascii")
            return _Encoded(base)
        base["storage"] = "hash"
        return _Encoded(base, constructible=False, paths=(path,))

    @staticmethod
    def encode_calculator_value(value: Any, path: str, inline_bytes: int) -> _Encoded:
        return _Encoded(*encode_calculator_payload(value, path=path, inline_array_bytes=inline_bytes))

    @staticmethod
    def encode_value(  # noqa: PLR0911
        value: Any, path: str, inline_bytes: int, *, output_names: dict[int, str] | None = None,
        owner: Any = None, keyword_settings: bool = False,
    ) -> _Encoded:
        """Encode an arbitrary Python value into a JSON-compatible payload."""
        if is_calculator_node(value):
            if output_names is not None and id(value) in output_names:
                return _Encoded({"type": "pipeline_output", "key": output_names[id(value)]})
            return _Encoder.encode_calculator_value(value, path, inline_bytes)
        if isinstance(value, Enum):
            return _Encoded({"type": "enum", "class": class_path(value), "value": value.value})
        if isinstance(value, np.generic):
            if isinstance(value, (np.longdouble, np.clongdouble)):
                return _Encoded({"type": "numpy_scalar", **_extended_scalar(value)})
            item = value.item()
            # Nonfinite fill values need the lossless binary path for strict JSON recipe keys.
            if value.dtype.kind not in "mM" and (
                type(item) in (bool, int, str) or (type(item) is float and np.isfinite(item))
            ):
                return _Encoded({"type": "numpy_scalar", "dtype": str(value.dtype), "value": item})
            if value.dtype.hasobject or dtype_has_metadata(value.dtype):
                raise TypeError("NumPy scalar signatures cannot store objects or dtype metadata.")
            scalar = _Encoder.array_payload(np.asarray(value), path, inline_bytes)
            return _merge_encoded({"type": "numpy_scalar", "array": scalar.value}, [scalar])
        if value is None or isinstance(value, (bool, int, float, str)):
            return _Encoded(value)
        if isinstance(value, Family):
            return _Encoded({"type": "family", "name": value.name})
        if isinstance(value, units.UnitBase):
            return _Encoded({"type": "unit", "value": unit_label_for_storage(value) or str(value)})
        if isinstance(value, np.ndarray):
            return _Encoder.array_payload(value, path, inline_bytes)

        def encode_child(item: Any, child_path: str) -> _Encoded:
            return _Encoder.encode_value(
                item, child_path, inline_bytes, output_names=output_names, owner=owner,
                keyword_settings=keyword_settings and getattr(type(owner), "_nested_keyword_settings", False),
            )

        if isinstance(value, (tuple, list)):
            # Repeated particle queries can contain millions of exact IDs.
            # Plain integers have no child metadata. Preserve registered node references.
            if type(value) is tuple and all(type(v) is int for v in value) and not any(map(is_calculator_node, value)):
                return _Encoded({"type": "tuple", "items": list(value)})
            items = [encode_child(item, f"{path}[{i}]") for i, item in enumerate(value)]
            kind = "tuple" if isinstance(value, tuple) else "list"
            return _merge_encoded({"type": kind, "items": [e.value for e in items]}, items)
        if isinstance(value, dict) or (output_names is not None and isinstance(value, Mapping)):
            pairs: list[dict[str, Any]] = []
            children: list[_Encoded] = []
            # Named Post settings (including nested camera records) are bound by
            # field name. Ordinary mappings may use their first item as a reference.
            entries = sorted(value.items(), key=lambda p: repr(p[0])) if keyword_settings else value.items()
            for i, (k, v) in enumerate(entries):
                ke = encode_child(k, f"{path}.key[{i}]")
                ve = encode_child(v, f"{path}[{repr(k)}]")
                pairs.append({"key": ke.value, "value": ve.value})
                children.extend((ke, ve))
            mapping: dict[str, Any] = {"type": "dict", "items": pairs}
            if len(pairs) > 1 and not keyword_settings and output_names is None:
                # Even a sorted input could previously hit a reversed computation.
                mapping["order_version"] = 1
            return _merge_encoded(mapping, children)
        if callable(value):
            return _non_constructible(value, path, "callables cannot be reconstructed from signature", owner)
        return _non_constructible(value, path, "unsupported value type", owner)


def _argument_value(calculator: Any, name: str) -> Any:
    """Return the value the constructor was given for *name*.

    ``params.fields`` records it before ``__post_init__`` runs, because that hook may
    replace a value with an equivalent object (``"ssc"`` -> ``CenPos("ssc")``); the
    recorded argument is what a label should print and what a signature should
    carry, so either way the same text describes the node.  Without a record (a
    slots-based subclass) the live value is used.
    """
    captured, value = captured_init_value(calculator, name)
    return value if captured else getattr(calculator, name, None)


def signature_fields(cls: type[Any]) -> tuple[Field[Any], ...]:
    """Return the fields named by the signature, in declaration order."""
    by_name = {item.name: item for item in fields(cls)}
    return tuple(by_name[spec.name] for spec in collect_param_specs(cls) if spec.signature and spec.name in by_name)


def _encoded_arguments(calculator: Any, path: str, inline_array_bytes: int) -> Iterator[tuple[str, _Encoded, bool]]:
    """Yield each constructor value and whether it matches a fixed default.

    A factory has no fixed default. Always retain its initialized value without
    calling it again. Preserve the spelling of declared defaults for display.
    """
    for item in signature_fields(type(calculator)):
        if not item.init:
            continue
        name = item.name
        encoded = _Encoder.encode_value(
            _argument_value(calculator, name), f"{path}.init.{name}", inline_array_bytes, owner=calculator,
            keyword_settings=item.metadata.get("keyword_settings", False),
        )
        if item.default is not MISSING:
            default = _Encoder.encode_value(item.default, f"{path}.init.{name}", inline_array_bytes, owner=calculator)
            if _canonical_payload(_canonical_identity(encoded.value)) == _canonical_payload(
                _canonical_identity(default.value)
            ):
                yield name, default, True
                continue
        yield name, encoded, False


def _encode_init_entries(calculator: Any, path: str, inline_array_bytes: int) -> list[tuple[str, _Encoded]]:
    """Only non-default arguments participate in the stored identity."""
    return [
        (name, value)
        for name, value, is_default in _encoded_arguments(calculator, path, inline_array_bytes)
        if not is_default
    ]
