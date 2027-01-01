"""Portable calculator signatures for reconstruction and indexing.

This module is intentionally separate from ``CalculatorBase.signature()``.
The existing runtime signature remains optimized for in-run cache keys, while
``CalculatorSignature`` stores enough structured data to reconstruct supported
calculator objects in the current Python environment.

Storage pattern
---------------
For persisting calculators alongside results, use the two-field pattern::

    sig = calculator_to_signature(calc)
    key = sig.pretty()  # human-readable, searchable
    data = sig.to_json()  # full signature for reconstruction

    # ... later ...
    calc = calculator_from_signature(data)

The convenience functions :func:`calculator_pack` and :func:`calculator_unpack`
streamline this workflow.

The private _encoding module prepares parameters for storage and labels.
This module owns the public container and reconstruction of stored values.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from dataclasses import dataclass, field, is_dataclass
from typing import TYPE_CHECKING, Any, Never

import numpy as np
from pynbody import units
from pynbody.family import get_family

from pynbodyext.calculate.interfaces import (
    decode_calculator_payload,
    encode_calculator_payload,
    is_calculator_node,
    registered_signature_type,
)
from pynbodyext.util import unique_fields
from pynbodyext.util._type import import_object

from ._encoding import (
    DEFAULT_INLINE_ARRAY_BYTES as DEFAULT_INLINE_ARRAY_BYTES,
    _canonical_identity,
    _canonical_payload,
    _encode_init_entries,
    _encoded_arguments,
    _Encoder,
    _encoding_scope,
    _restore_extended_scalar,
    _restore_sim_array,
    _scalar_from_array,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SIGNATURE_SCHEMA = "pynbodyext.calculator.signature/v2"
__all__ = [
    "CalculatorSignature",
    "calculator_from_signature",
    "calculator_to_signature",
    "calculator_pack",
    "calculator_unpack",
    "calculator_pretty_init_args",
    "calculator_parameter_rows",
]


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------


def _pipeline_output_values(payload: dict[str, Any], decode: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Resolve ordered output bindings, optionally decoding each distinct recipe once."""
    outputs: dict[str, Any] = {}
    for item in payload["outputs"]:
        if item["key"] in outputs:
            raise ValueError(f"duplicate pipeline output {item['key']!r}")
        if "same_as" in item:
            value = outputs[item["same_as"]]
        else:
            value = item["value"] if decode is None else decode(item["value"])
        outputs[item["key"]] = value
    return outputs


def _source_method(node: dict[str, Any] | None) -> str | None:
    """Ask registered producers along the explicit source chain, without importing or rebuilding a recipe."""
    while isinstance(node, dict):
        if node.get("node") == "scoped":
            node = node["base"]
            continue
        init = node.get("init", {})
        producer = registered_signature_type(node.get("class", ""))
        describe = getattr(producer, "_source_method", None)
        if describe is not None and (method := describe(init)) is not None:
            return str(method)
        node = init.get("source")
    return None


def _contains_session_identity(value: Any) -> bool:
    """Recognise session-only leaves in compact payloads, which omit the schema and stability."""
    if isinstance(value, list):
        return any(_contains_session_identity(item) for item in value)
    if not isinstance(value, dict):
        return False
    kind = value.get("node")
    if (
        kind == "lambda_property"
        or value.get("type") == "unsupported"
        or (value.get("type") == "array" and ("sha256" not in value or value.get("storage") == "object_hash"))
    ):
        return True
    for key, item in value.items():
        if (kind, key) in (("dataclass", "init"), ("generic", "identity")) and isinstance(item, dict):
            # These mappings hold scientific parameter names. Only their values
            # are encoded nodes, even if a parameter happens to be named 'type'.
            if (kind == "generic" and "opaque_id" in item) or any(_contains_session_identity(v) for v in item.values()):
                return True
        elif _contains_session_identity(item):
            return True
    return False


def _freeze_signature_value(value: Any) -> Any:
    if isinstance(value, bool):
        return ("bool", value)
    if value is None or isinstance(value, (str, int, float)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, list):
        return tuple(_freeze_signature_value(item) for item in value)
    if isinstance(value, tuple):
        return ("tuple", tuple(_freeze_signature_value(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (str(key), _freeze_signature_value(item))
                for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
            ),
        )
    raise TypeError(f"unsupported signature payload value: {type(value)!r}")


# ---------------------------------------------------------------------------
# CalculatorSignature — public API
# ---------------------------------------------------------------------------


def _reject_edit(*args: Any, **kwargs: Any) -> Never:
    raise ValueError("Cannot edit a signed recipe. Use as_dict() for an editable copy.")


class _RecipeDict(dict[str, Any]):
    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _reject_edit

    def __reduce__(self) -> Any:
        return type(self), (dict(self),)


class _RecipeList(list[Any]):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = append = insert = extend = _reject_edit
    pop = remove = reverse = sort = clear = _reject_edit

    def __reduce__(self) -> Any:
        return type(self), (list(self),)


def _recipe_tree(value: Any, *, readonly: bool) -> Any:
    if isinstance(value, dict):
        return (_RecipeDict if readonly else dict)((k, _recipe_tree(v, readonly=readonly)) for k, v in value.items())
    if isinstance(value, list):
        return (_RecipeList if readonly else list)(_recipe_tree(v, readonly=readonly) for v in value)
    if isinstance(value, tuple):
        return tuple(_recipe_tree(v, readonly=readonly) for v in value)
    return value


@dataclass(frozen=True, slots=True)
class CalculatorSignature:
    """Structured signature for one calculator graph.

    ``payload`` is JSON-compatible and can be hashed or stored.  Two independent
    properties describe what the signature is good for:

    ``constructible``
        The payload can rebuild the calculator (:func:`calculator_from_signature`).
        False when a part can only be identified, not rebuilt — a large array
        kept by its content hash, a callable, a custom node without a decoder.
        ``non_constructible_paths`` names those parts.
    ``stable``
        The payload — hence :attr:`hash` — is the same in every Python session
        for an equal calculator, so it can key data that outlives the process
        (a persistent result store, a table of galaxies).  False when a part is
        identified by something session-specific, such as an opaque node's token or
        the ``repr`` of a function; such a signature still separates calculators
        within one run.  ``unstable_paths`` names those parts.

    Examples
    --------
    Inspect both flags before choosing a storage or reconstruction path. Compare
    graph identities after a JSON round trip.

    >>> from pynbodyext.calculate.result.signature import CalculatorSignature
    >>> from pynbodyext.properties import ParamSum
    >>> recipe = ParamSum("mass").to_signature()
    >>> assert recipe.constructible and recipe.stable
    >>> copy = CalculatorSignature.from_json(recipe.to_json())
    >>> assert copy.same_identity(recipe)
    >>> assert not copy.same_identity(ParamSum("temp").to_signature())
    """

    payload: dict[str, Any]
    constructible: bool = True
    non_constructible_paths: tuple[str, ...] = ()
    stable: bool = True
    unstable_paths: tuple[str, ...] = ()
    #: Memoised immutable payload.  ``None`` means "not yet computed"; the frozen
    #: payload is never ``None``.  Excluded from equality/hash so the memo does
    #: not affect signature identity.
    _frozen_cache: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _recipe_tree(self.payload, readonly=True))

    @property
    def hash(self) -> str:
        """Return the content hash of this signature: sha256 hex of schema + identity.

        Only what identifies the computation is hashed — the schema version and
        :meth:`identity`, the canonical form of the payload.  The descriptive flags
        (``constructible``, ``stable`` and their paths) are derived from the
        payload and are left out, so they can evolve without moving any key.
        Equal for equal calculators in every session when :attr:`stable` is true.
        """
        identity = {"schema": SIGNATURE_SCHEMA, "payload": self.identity()}
        return hashlib.sha256(_canonical_payload(identity).encode("utf-8")).hexdigest()

    def identity(self) -> Any:
        """The payload in canonical form: what two signatures must share to be equal.

        Numbers compare by value — an integral float reads as the integer it
        equals, so ``Sphere(30)`` and ``Sphere(30.0)`` share a key — while the
        payload itself keeps the values as given, for rebuilding and display.
        """
        return _canonical_identity(self.payload)

    def same_identity(self, other: CalculatorSignature) -> bool:
        """Compare the full canonical payloads, including corresponding NaN values."""
        return _canonical_payload(self.identity()) == _canonical_payload(other.identity())

    def short_hash(self, *, length: int = 12) -> str:
        """Return a display prefix of the signature hash, using twelve characters by default."""
        return self.hash[:length]

    def frozen_payload(self) -> Any:
        """Return the frozen (canonicalised) payload, computed at most once.

        The payload is immutable, so the deep freeze that walks nested values
        only needs to happen on the first request; subsequent ``cache_key()``
        calls reuse the memoised result instead of re-walking the whole payload.
        """
        cached = self._frozen_cache
        if cached is None:
            cached = _freeze_signature_value(self.payload)
            object.__setattr__(self, "_frozen_cache", cached)
        return cached

    def cache_key(self) -> tuple[Any, ...]:
        """Return a tagged tuple containing the frozen calculator payload for cache lookup."""
        return ("calculator_signature", self.frozen_payload())

    def as_dict(self, *, full: bool = False) -> dict[str, Any]:
        """Return an independent, editable JSON-compatible dictionary."""
        return _recipe_tree(self._envelope(full), readonly=False)

    def _envelope(self, full: bool) -> dict[str, Any]:
        data: dict[str, Any] = {"payload": self.payload}
        if full:
            data["schema"] = SIGNATURE_SCHEMA
        if full or not self.constructible:
            data["constructible"] = self.constructible
        if full or self.non_constructible_paths:
            data["non_constructible_paths"] = list(self.non_constructible_paths)
        if full or not self.stable:
            data["stable"] = self.stable
        if full or self.unstable_paths:
            data["unstable_paths"] = list(self.unstable_paths)
        return data

    def to_json(self, *, indent: int | None = None, full: bool = False) -> str:
        """Serialize the signature dictionary as sorted JSON with optional indentation and full metadata."""
        return json.dumps(
            self._envelope(full), sort_keys=True, separators=(",", ":") if indent is None else None, indent=indent
        )

    def pretty(self) -> str:
        """Return a compact canonical expression for this signature."""
        from .render import SignaturePrinter

        return SignaturePrinter.calculator(self.payload)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalculatorSignature:
        """Validate the serialized signature schema and reconstruct the signature from its payload."""
        schema = data.get("schema")
        if schema is not None and schema != SIGNATURE_SCHEMA:
            raise ValueError(f"unsupported calculator signature schema: {data.get('schema')!r}")
        payload = data.get("payload")
        if not isinstance(payload, dict):
            raise TypeError("calculator signature payload must be a dictionary")
        if "stable" in data:
            stable = bool(data["stable"])
        else:
            stable = not _contains_session_identity(payload)
        return cls(
            payload=payload,
            constructible=bool(data.get("constructible", True)),
            non_constructible_paths=tuple(str(p) for p in data.get("non_constructible_paths", ())),
            stable=stable,
            unstable_paths=tuple(str(p) for p in data.get("unstable_paths", ())),
        )

    @classmethod
    def from_json(cls, text: str) -> CalculatorSignature:
        """Decode a JSON object and validate it as a calculator signature."""
        data = json.loads(text, object_pairs_hook=unique_fields)
        if not isinstance(data, dict):
            raise TypeError("calculator signature JSON must decode to a dictionary")
        return cls.from_dict(data)


def _decode_array(payload: dict[str, Any]) -> Any:
    if payload.get("storage") != "inline":
        raise ValueError("cannot reconstruct hash-only array signature")
    raw = base64.b64decode(payload["data"].encode("ascii"))
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    if payload.get("simarray"):
        array = _restore_sim_array(array, payload)
    elif "conversion_context" in payload:
        raise ValueError("array conversion context requires a SimArray")
    if "mask" in payload:
        array = np.ma.array(
            array,
            mask=_decode_value(payload["mask"]),
            fill_value=_decode_value(payload["fill"]),
            hard_mask=payload["hard"],
        )
        if "mask_units" in payload:
            array.units = units.Unit(payload["mask_units"])
    return array


def _decode_numpy_scalar(payload: dict[str, Any]) -> Any:
    if "parts" in payload:
        return _restore_extended_scalar(payload)
    if "array" in payload:
        return _scalar_from_array(_decode_array(payload["array"]))
    return _scalar_from_array(np.asarray(payload["value"], dtype=payload["dtype"]))


def _decode_value(payload: Any) -> Any:
    """Decode nested nodes directly. Only a complete envelope needs a signature check."""
    if not isinstance(payload, dict):
        return payload
    if "node" in payload:
        return decode_calculator_payload(payload)
    kind = payload.get("type")
    if kind == "calculator":
        nested = payload["value"]
        return calculator_from_signature(nested) if "payload" in nested else decode_calculator_payload(nested)
    if kind == "unsupported":
        raise ValueError(f"cannot reconstruct unsupported value at {payload.get('class')}: {payload.get('reason')}")
    handler = _VALUE_DECODERS.get(kind) if isinstance(kind, str) else None
    if handler is None:
        raise ValueError(f"unsupported encoded value type: {kind!r}")
    return handler(payload)


def _decode_mapping(payload: dict[str, Any]) -> dict[Any, Any]:
    """Read historical item lists and reject ambiguous keys or unknown ordering rules."""
    version = payload.get("order_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError(f"unsupported mapping order_version: {version!r}")
    result: dict[Any, Any] = {}
    for item in payload["items"]:
        key = _decode_value(item["key"])
        if key in result:
            raise ValueError(f"duplicate mapping key: {key!r}")
        result[key] = _decode_value(item["value"])
    return result


_VALUE_DECODERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "scalar": lambda p: p.get("value"),
    "numpy_scalar": _decode_numpy_scalar,
    "enum": lambda p: import_object(p["class"])(p["value"]),
    "family": lambda p: get_family(p["name"], False),
    "unit": lambda p: units.Unit(p["value"]),
    "array": _decode_array,
    "tuple": lambda p: tuple(_decode_value(item) for item in p["items"]),
    "list": lambda p: [_decode_value(item) for item in p["items"]],
    "dict": _decode_mapping,
}


def calculator_to_signature(
    calculator: Any, *, inline_array_bytes: int = DEFAULT_INLINE_ARRAY_BYTES, _path: str = "calculator"
) -> CalculatorSignature:
    """Return a structured signature for a calculator graph.

    Parameters
    ----------
    calculator : calculator
        Root whose configuration and dependencies should be encoded.
    inline_array_bytes : int
        Byte budget for embedding array values in the payload.
    _path : str
        Root label used for diagnostic paths.

    Returns
    -------
    CalculatorSignature
        Payload with separate flags and paths for reconstruction failures
        and session-specific inputs. Check both before persistent reuse.

    See Also
    --------
    decode_calculator_payload : Reconstruct a trusted, constructible graph.

    Notes
    -----
    The encoder walks the recipe and its dependencies. A stable identity enables
    comparison across sessions, whereas reconstructibility concerns whether the stored
    payload can rebuild the graph. Inspect the diagnostic paths for both properties
    before planning replay.

    Examples
    --------
    >>> from pynbodyext.calculate.result.signature import calculator_to_signature
    >>> from pynbodyext.properties import ParamSum
    >>> sig = calculator_to_signature(ParamSum("mass"))
    >>> assert sig.constructible and sig.stable
    """
    with _encoding_scope():
        payload, constructible, paths, unstable = encode_calculator_payload(
            calculator, path=_path, inline_array_bytes=inline_array_bytes
        )
    return CalculatorSignature(
        payload=payload,
        constructible=constructible,
        non_constructible_paths=paths,
        stable=not unstable,
        unstable_paths=unstable,
    )


def calculator_from_signature(signature: CalculatorSignature | dict[str, Any] | str) -> Any:
    """Reconstruct a calculator from a trusted, constructible signature.

    Reconstruction can import the classes named in the signature and run their
    constructors or custom reconstruction hooks. Supply only recipes from a
    source whose Python code you trust.

    Parameters
    ----------
    signature : CalculatorSignature, dict or str
        Trusted signature object, dictionary representation or JSON string.

    Returns
    -------
    calculator
        Rebuilt graph ready to evaluate on a compatible simulation.

    Raises
    ------
    ValueError
        If the signature cannot reconstruct every required component.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Reconstruct a trusted
    recipe, then evaluate it on the chosen input. The recipe contains the
    operation and its parameters independently of the measured snapshot.

    >>> from pynbodyext.calculate.result.signature import calculator_from_signature
    >>> from pynbodyext.properties import ParamSum
    >>> recipe = ParamSum("mass").to_signature()
    >>> assert recipe.constructible
    >>> plan = calculator_from_signature(recipe)
    >>> assert float(plan(sim).in_units("Msol")) == 4
    """
    if isinstance(signature, str):
        signature = CalculatorSignature.from_json(signature)
    elif isinstance(signature, dict):
        signature = CalculatorSignature.from_dict(signature)

    if not isinstance(signature, CalculatorSignature):
        raise TypeError(f"expected CalculatorSignature, dict, or JSON string; got {type(signature)!r}")
    if not signature.constructible:
        paths = ", ".join(signature.non_constructible_paths) or "unknown"
        raise ValueError(f"calculator signature is not constructible; non-constructible paths: {paths}")

    return decode_calculator_payload(signature.payload)


def calculator_pretty_init_args(calculator: Any, *, inline_array_bytes: int = DEFAULT_INLINE_ARRAY_BYTES) -> str:
    """Return a pretty-printed string of the calculator's init arguments.

    Every positional parameter is rendered, including when it has its declared
    default. Keyword-only parameters at a fixed declared default are omitted.
    Values produced by a default factory are rendered explicitly. A live class
    supplies its declaration directly, even for a locally defined calculator.

    Parameters
    ----------
    calculator : calculator
        Dataclass instance whose constructor arguments should be displayed.
    inline_array_bytes : int, default 128
        Maximum size of an array to embed during signature encoding.

    Returns
    -------
    str
        Argument display text or an empty string for a non-dataclass object.

    Examples
    --------
    Use formatted arguments in a display label. Retain signature JSON separately
    for reconstruction.

    >>> from pynbodyext.calculate.result.signature import calculator_pretty_init_args
    >>> from pynbodyext.properties import ParamSum
    >>> mass = calculator_pretty_init_args(ParamSum("mass"))
    >>> temp = calculator_pretty_init_args(ParamSum("temp"))
    >>> assert "mass" in mass and mass != temp
    """
    if not is_dataclass(calculator):
        return ""

    from .render import TreePrinter

    payload = {
        "class": type(calculator),
        "init": {name: enc.value for name, enc in _encode_init_entries(calculator, "init", inline_array_bytes)},
    }
    return TreePrinter._dataclass_args(payload, inline_array_bytes)


def calculator_parameter_rows(
    calculator: Any, *, inline_array_bytes: int = DEFAULT_INLINE_ARRAY_BYTES
) -> list[tuple[str, str, bool]]:
    """Return ``(name, value, is_default)`` for every signature parameter of *calculator*.

    The table counterpart of :func:`calculator_pretty_init_args`: every parameter
    that takes part in the signature, in declaration order — keyword-only ones
    too, since a table has room for them — with the value spelled the way the
    signature expression spells it and a flag for "left at its declared default".
    Hand-written nodes can also declare constructor values through their
    ``signature_payload`` mapping.

    Parameters
    ----------
    calculator : calculator
        Instance whose signature parameters should be inspected.
    inline_array_bytes : int, default 128
        Maximum size of an array to embed during signature encoding.

    Returns
    -------
    list of tuple
        Each row holds a name, display string and declared-default flag.
        Graph reconstruction requires the signature.

    Examples
    --------
    Inspect a constructor setting by name and check whether it was a declared
    default.

    >>> from pynbodyext.calculate.result.signature import calculator_parameter_rows
    >>> from pynbodyext.properties import ParamSum
    >>> rows = calculator_parameter_rows(ParamSum("mass"))
    >>> assert len(rows) == 1
    >>> name, display, default = rows[0]
    >>> assert name == "parameter" and "mass" in display and not default
    """
    from .render import SignaturePrinter

    if not is_dataclass(calculator):
        identity = calculator.signature_payload() if is_calculator_node(calculator) else None
        return [
            (
                name,
                SignaturePrinter.value(_Encoder.encode_value(value, f"init.{name}", inline_array_bytes).value),
                False,
            )
            for name, value in (identity or {}).items()
        ]

    return [
        (name, SignaturePrinter.value(encoded.value), is_default)
        for name, encoded, is_default in _encoded_arguments(calculator, "init", inline_array_bytes)
    ]


# ---------------------------------------------------------------------------
# Storage helpers (two-field pattern)
# ---------------------------------------------------------------------------


def calculator_pack(calculator: Any, *, inline_array_bytes: int = DEFAULT_INLINE_ARRAY_BYTES) -> tuple[str, str]:
    """Pack a calculator into a ``(pretty_key, signature_json)`` pair for storage.

    This is the recommended persistence pattern:

    - *pretty_key* — a compact, human-readable string suitable for display,
      search, and manual inspection (see :meth:`CalculatorSignature.pretty`).
    - *signature_json* — the serialized signature. Constructible recipes can
      be passed to :func:`calculator_unpack` or :func:`calculator_from_signature`
      to reconstruct the original calculator.

    Parameters
    ----------
    calculator : CalculatorBase
        The calculator to pack for storage.
    inline_array_bytes : int, optional
        Maximum array size in bytes to inline in the signature payload.

    Returns
    -------
    tuple[str, str]
        ``(pretty_key, signature_json)``.

    Examples
    --------
    Store both fields and inspect the reconstruction flag. The display label
    alone cannot restore a recipe. Large array parameters may be represented only
    by a content digest.

    >>> from pynbodyext.calculate.result.signature import calculator_pack
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.result.signature import CalculatorSignature
    >>> plan = ParamSum("mass")
    >>> label, text = calculator_pack(plan)
    >>> recipe = CalculatorSignature.from_json(text)
    >>> assert "mass" in label and recipe.constructible
    >>> assert recipe.same_identity(plan.to_signature())
    """
    sig = calculator_to_signature(calculator, inline_array_bytes=inline_array_bytes)
    return sig.pretty(), sig.to_json()


def calculator_unpack(signature_json: str, *, pretty_key: str | None = None) -> Any:
    """Reconstruct a calculator from its stored signature JSON.

    This is a thin wrapper around :func:`calculator_from_signature` that
    accepts the *signature_json* field produced by :func:`calculator_pack`.

    Parameters
    ----------
    signature_json : str
        Trusted JSON previously returned by :func:`calculator_pack`. Reconstruction
        may import classes and run their Python constructors or hooks.
    pretty_key : str, optional
        The corresponding human-readable key.  Not used for reconstruction;
        accepted only for API symmetry / self-documenting call sites.

    Returns
    -------
    Any
        The reconstructed calculator object.

    Raises
    ------
    ValueError
        If the signature is not constructible.
    TypeError
        If *signature_json* is not a valid signature JSON string.

    Examples
    --------
    Rebuild from trusted JSON produced locally. The optional label is display
    metadata and is ignored during decoding.

    >>> from pynbodyext.calculate.result.signature import calculator_unpack
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.result.signature import calculator_pack
    >>> plan = ParamSum("mass")
    >>> label, text = calculator_pack(plan)
    >>> restored = calculator_unpack(text, pretty_key=label)
    >>> assert restored.signature_key == plan.signature_key
    """
    return calculator_from_signature(signature_json)
