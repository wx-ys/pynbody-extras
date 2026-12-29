"""Portable value codec for persisting calculator results.

A calculator result value can be a scalar, a numpy array, a pynbody
:class:`SimArray` carrying units, or an arbitrary nested structure built from
those.  :class:`ValueCodec` turns such values into a self-describing,
JSON-compatible ``dict`` so in-memory and SQL stores can persist them without
knowing about numpy or pynbody. Bin snapshots opt into lossless array compression
and supply their shared coordinates and fields through the BinValue hook.

Every encoded value is tagged with a ``"__kind"`` discriminator. Numeric arrays
use raw C-contiguous bytes, dtype and shape; object arrays use shaped, flat
elements, and structured arrays use NPY with pickle disabled and a maximum
header size of 1 MiB. Sim arrays also
carry their units string. Structured object fields, dtype metadata and layouts
that NPY cannot represent losslessly are rejected during encoding. Other values
that are not natively representable fall back to a pickled opaque blob, keeping
common cases portable and diff-friendly. ExternalFileRef has an explicit
versioned descriptor tag; encoding, decoding and hashing it never inspect files.

The codec depends on ``numpy``, the stdlib-only external-file value type (and a
lazy import of ``pynbody.array.SimArray``), never on calculators or store adapters.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import math
import pickle
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np

from pynbodyext.calculate.interfaces import make_node
from pynbodyext.calculate.result._encoding import _extended_scalar, _restore_extended_scalar, _scalar_from_array
from pynbodyext.util.arrays import dtype_has_metadata, unit_label_for_storage

from .external import ExternalFileRef
from .measurements import Measurement

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["ValueCodec", "external_outputs"]

_VISUAL_VALUES = (
    "photometric_fit_v1",
    "camera_v1",
    "transfer_v1",
    "camera_path_v1",
    "render_frame_v1",
    "evolution_frame_v1",
    "view_v1",
)

# Wide scientific records can exceed NumPy's default 10,000-byte NPY header limit.
_MAX_NPY_HEADER_SIZE = 1024 * 1024


def external_outputs(
    data: dict[str, Any], path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], dict[str, Any]]]:
    """Find external product descriptors in a result without touching files.

    Parameters
    ----------
    data : dict
        Codec-encoded result. Only string-keyed dictionary entries are traversed.
    path : tuple of str
        Prefix to prepend to discovered paths.

    Yields
    ------
    tuple
        Key path and encoded visualization descriptor. File presence and
        integrity require a separate check.

    Notes
    -----
    Traversal descends through string-keyed entries in encoded dictionaries and stops at
    each viz_hdf5_v1 envelope. Each yielded path identifies a logical output. Resolution
    of the file and verification of its contents are separate operations.

    Examples
    --------
    >>> from pynbodyext.calculate.store.codec import external_outputs
    >>> product = {"__kind": "viz_hdf5_v1"}
    >>> assert list(external_outputs(product)) == [((), product)]
    """
    if data.get("__kind") == "viz_hdf5_v1":
        yield path, data
    elif data.get("__kind") == "dict":
        for key, item in data["items"]:
            if key["kind"] == "str":
                yield from external_outputs(item, (*path, key["text"]))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _canonical_payload(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_structured_header(buffer: io.BytesIO) -> None:
    """Check the declared NPY header length before NumPy reads or parses its text."""
    buffer.seek(0)
    version = np.lib.format.read_magic(buffer)
    if version not in ((1, 0), (2, 0), (3, 0)):
        raise ValueError(f"unsupported NPY format {version}")
    # NPY v1 stores the length in two little-endian bytes, v2 and v3 in four.
    length = int.from_bytes(buffer.read(2 if version == (1, 0) else 4), "little")
    if length > _MAX_NPY_HEADER_SIZE:
        raise ValueError(f"structured NPY header exceeds {_MAX_NPY_HEADER_SIZE} bytes")
    buffer.seek(0)


def _validate_structured_dtype(dtype: np.dtype[Any]) -> None:
    """Check header readability without allocating another full value array."""
    if dtype_has_metadata(dtype):
        raise TypeError("structured dtype metadata is unsupported")
    buffer = io.BytesIO()
    try:
        np.save(buffer, np.empty(0, dtype=dtype), allow_pickle=False)
        _check_structured_header(buffer)
        restored = np.load(buffer, allow_pickle=False, max_header_size=_MAX_NPY_HEADER_SIZE)
        if restored.dtype != dtype:
            raise ValueError("NPY changes the structured dtype")
    except (TypeError, ValueError) as exc:
        raise TypeError(f"structured dtype header cannot be represented losslessly: {exc}") from exc


def _same_key(key: Any, restored: Any) -> bool:
    """Preserve scalar types inside tuple keys, including bool versus int."""
    if type(key) is not type(restored):
        return False
    if isinstance(key, tuple):
        return len(key) == len(restored) and all(_same_key(a, b) for a, b in zip(key, restored, strict=True))
    return bool(key == restored)


class BinValue:
    """Nominal hook for live and detached grids. Never probe arbitrary objects for fields."""

    def _bin_payload(self) -> dict[str, Any]:
        raise NotImplementedError

    def __deepcopy__(self, memo: dict[int, Any]) -> BinValue:
        """A Study cell copies measurements, never the live particle graph."""
        return make_node("saved_bins", self._bin_payload())


class ValueCodec:
    """Encode arbitrary result values to portable dicts and back.

    Parameters
    ----------
    raise_on_opaque : bool, default: True
        When True, values that are not natively representable and are not
        pickle-able raise :class:`TypeError`.  When False, such values are
        encoded as a non-portable marker instead of failing.

    portable_only : bool, default: False
        Reject opaque values and keys that cannot round-trip portably. This
        also disallows decoding opaque pickle payloads.

    Notes
    -----
    Round-tripping through the codec is stable: ``decode(encode(x))`` returns a
    value equal to ``x`` for supported types (numpy arrays compare element-wise
    via ``==``; units are preserved for :class:`SimArray`).

    NumPy scalars retain their dtype. Dictionary keys support Python strings,
    integers, floats, booleans, None and tuples of Python literals. The existing
    tuple-key format stores their literal text; nonliteral representations
    (such as ``(nan,)`` or a custom object's repr) raise :class:`ValueError`
    during decoding rather than silently changing the key's identity.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.calculate import ValueCodec
    >>> codec = ValueCodec(portable_only=True)
    >>> decoded = codec.decode(codec.encode(SimArray([1., 2.], "kpc")))
    >>> assert np.allclose(decoded.in_units("pc"), [1000, 2000])
    """

    def __init__(
        self, *, raise_on_opaque: bool = True, portable_only: bool = False, compress_arrays: bool = False
    ) -> None:
        self.raise_on_opaque = raise_on_opaque
        self._portable_only = portable_only
        self._compress_arrays = compress_arrays

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(self, value: Any) -> dict[str, Any]:
        """Return a JSON-compatible dict describing ``value``."""
        return self._encode(value)

    def encode_result(self, value: Any) -> dict[str, Any]:
        """Encode at the store boundary.

        Only this hook may create external data files.
        """
        return self.encode(value)

    def decode(self, data: dict[str, Any]) -> Any:
        """Reconstruct a value from a dict produced by :meth:`encode`."""
        if not isinstance(data, dict):
            raise TypeError(f"encoded value must be a dict, got {type(data)!r}")
        return self._decode(data)

    def bin_outputs(
        self, data: dict[str, Any], path: tuple[str, ...] = ()
    ) -> Iterator[tuple[tuple[str, ...], dict[str, Any]]]:
        """Find encoded grids, including named Pipeline outputs, without decoding arrays."""
        if data.get("__kind") == "dict":
            for name, item in data["items"]:
                if name["kind"] == "str":
                    yield from self.bin_outputs(item, (*path, name["text"]))
        elif data.get("__kind") == "bins_v1":
            yield path, data

    def bin_summaries(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Project grid metadata at write time without copying array bytes."""

        def units(fields: dict[str, Any]) -> dict[str, str | None]:
            return {key: item["data"].get("units") for key, item in fields.items()}

        summaries = []
        for path, node in self.bin_outputs(payload):
            axes = []
            for axis in node["axes"]:
                edges = axis["edges"]
                shape = edges["shape"]
                axes.append(
                    {
                        "alias": axis["alias"],
                        "bins": shape[0] - 1 if len(shape) == 1 else shape[0],
                        "units": edges.get("units", axis["units"]),
                    }
                )
            summaries.append(
                {
                    "output": list(path),
                    "axes": axes,
                    "fields": units(node["fields"]),
                    "subsets": {name: units(fields) for name, fields in node["subsets"].items()},
                }
            )
        return summaries

    def content_hash(self, value: Any) -> str:
        """Hash the encoded value; external-file hashes describe descriptors only."""
        return hashlib.sha256(_canonical_payload(self.encode(value)).encode("utf-8")).hexdigest()

    def size_bytes(self, value: Any) -> int:
        """Return the encoded payload size in bytes (for store classification)."""
        return len(_canonical_payload(self.encode(value)).encode("utf-8"))

    def kind(self, value: Any) -> str:
        """Encode the full value and return its ``__kind`` tag."""
        return str(self._encode(value).get("__kind", "unknown"))

    # ------------------------------------------------------------------
    # Encoding internals
    # ------------------------------------------------------------------

    def _encode(self, value: Any) -> dict[str, Any]:  # noqa: PLR0911
        if value is None:
            return {"__kind": "none"}

        if isinstance(value, bool):
            return {"__kind": "bool", "value": value}

        if isinstance(value, Measurement):
            return {"__kind": "measurement_v1", "record": type(value).record_type(), "data": self._encode(dict(value))}
        if hasattr(type(value), "_image_payload"):
            return {"__kind": "image_v1", "data": self._encode(value._image_payload())}
        if hasattr(type(value), "_isophote_payload"):
            return {"__kind": "isophotes_v1", "data": self._encode(value._isophote_payload())}
        if hasattr(type(value), "_kinemetry_payload"):
            return {"__kind": "kinemetry_v1", "data": self._encode(value._kinemetry_payload())}
        if hasattr(type(value), "_multiband_payload"):
            return {"__kind": "multiband_v1", "data": self._encode(value._multiband_payload())}
        viz_kind = getattr(type(value), "_viz_kind", None)
        if viz_kind in _VISUAL_VALUES:
            return {"__kind": viz_kind, "data": self._encode(value.to_dict())}
        if np.ma.isMaskedArray(value):
            # NumPy's default fill may exceed the dtype's range (e.g. uint8).
            # Reconstruct it as a default, avoiding a lossy explicit cast.
            # Reading .fill_value tries to cache the default on NumPy's read-only masked singleton.
            fill = np.asarray(np.ma.default_fill_value(value) if value is np.ma.masked else value.fill_value)
            default = np.array_equal(fill, np.ma.default_fill_value(value))
            masked = {
                "__kind": "masked_array_v1",
                "data": self._encode(value.data),
                "mask": self._encode(np.ma.getmask(value)),
                "fill": self._encode(None if default else fill),
                "hard": bool(value.hardmask),
            }
            # Study columns carry their unit on the mask wrapper. A wrapped
            # SimArray already stores its own unit in the nested data payload.
            label = unit_label_for_storage(getattr(value, "units", None))
            if label is not None:
                masked["units"] = label
            return masked
        if isinstance(value, np.ndarray):
            field_payload = getattr(type(value), "_field_payload", None)
            if field_payload is not None and bool(getattr(value, "shape_bins", ())):
                return {"__kind": "bin_field_v1", "grid": field_payload(value)}
            return self._encode_array(value)

        if isinstance(value, np.generic):
            if isinstance(value, (np.longdouble, np.clongdouble)):
                return {"__kind": "np_scalar", **_extended_scalar(value)}
            if value.dtype.kind in "cmMV":
                return {"__kind": "np_scalar", "array": self._encode_array(np.asarray(value))}
            return {"__kind": "np_scalar", "dtype": str(value.dtype), "value": self._encode(value.item())}

        if isinstance(value, str):
            return {"__kind": "str", "value": value}

        if isinstance(value, bytes):
            return {"__kind": "bytes", "data_b64": _b64(value)}

        if isinstance(value, int):
            return {"__kind": "int", "value": int(value)}

        if isinstance(value, float):
            return self._encode_float(value)

        if isinstance(value, (list, tuple)):
            if self._portable_only and type(value) not in (list, tuple):
                raise ValueError("custom sequence types are not portable")
            return {"__kind": "seq", "seq_kind": type(value).__name__, "items": [self._encode(v) for v in value]}

        if isinstance(value, dict):
            if self._portable_only and type(value) is not dict:
                raise ValueError("custom mapping types are not portable")
            return {"__kind": "dict", "items": self._encode_dict(value)}

        if isinstance(value, ExternalFileRef):
            return {"__kind": "external_file_ref_v1", "descriptor": value._to_payload()}

        if isinstance(value, BinValue):
            return {"__kind": "bins_v1", **value._bin_payload()}

        return self._encode_opaque(value)

    def _encode_array(self, value: np.ndarray) -> dict[str, Any]:
        units = unit_label_for_storage(getattr(value, "units", None))
        kind = "sim_array" if units is not None else "array"

        if value.dtype.fields is not None:
            if value.dtype.hasobject:
                raise TypeError("structured arrays containing object fields are unsupported")
            _validate_structured_dtype(value.dtype)
            buffer = io.BytesIO()
            try:
                np.save(buffer, np.asarray(value), allow_pickle=False)
                _check_structured_header(buffer)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"structured array cannot be represented losslessly: {exc}") from exc
            payload: dict[str, Any] = {"__kind": "structured_array_v1", "data_b64": _b64(buffer.getvalue())}
            if units is not None:
                payload["units"] = units
            return payload

        if dtype_has_metadata(value.dtype):
            raise TypeError("array dtype metadata is unsupported")
        if value.dtype.kind == "O":
            payload = {
                "__kind": "array_objects_v2",
                "shape": list(value.shape),
                "items": [self._encode(item) for item in value.flat],
            }
            if units is not None:
                payload["units"] = units
            return payload

        raw = np.ascontiguousarray(value).tobytes()
        if self._compress_arrays and len(raw) >= 1024:
            compressed = zlib.compress(raw, level=1)
            if len(compressed) <= len(raw) * 7 // 8:
                raw, kind = compressed, "array_zlib_v1"
        payload = {"__kind": kind, "dtype": str(value.dtype), "shape": list(value.shape), "data_b64": _b64(raw)}
        if units is not None:
            payload["units"] = units
        return payload

    def _encode_float(self, value: float) -> dict[str, Any]:
        if math.isnan(value):
            return {"__kind": "float", "special": "nan"}
        if math.isinf(value):
            return {"__kind": "float", "special": "inf" if value > 0 else "-inf"}
        return {"__kind": "float", "value": value}

    def _encode_opaque(self, value: Any) -> dict[str, Any]:
        if self._portable_only:
            raise ValueError(f"value of type {type(value).__name__} is not portable")
        try:
            payload = pickle.dumps(value)
        except Exception as exc:  # noqa: BLE001
            if not self.raise_on_opaque:
                return {"__kind": "unencoded", "type": f"{type(value).__module__}.{type(value).__qualname__}"}
            raise TypeError(f"cannot encode value of type {type(value)!r} for result store") from exc
        cls = type(value)
        return {"__kind": "opaque", "type": f"{cls.__module__}.{cls.__qualname__}", "pickle_b64": _b64(payload)}

    def _encode_dict(
        self, value: dict[Any, Any], *, results: bool = False
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Encode a dict with typed tags for scalar and literal tuple keys.

        JSON object keys are always strings, so to round-trip an ``int``,
        ``float``, ``bool``, ``tuple``, or ``None`` key we tag each key with its
        type.  The sort uses the type name then the string form so the order is
        stable regardless of key type.
        """
        items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        encode = self.encode_result if results else self._encode
        for key, item in value.items():
            items.append((self._encode_dict_key(key), encode(item)))
        items.sort(key=lambda pair: (pair[0]["kind"], pair[0]["text"]))
        return items

    def _encode_dict_key(self, key: Any) -> dict[str, Any]:
        data = {"kind": type(key).__name__, "text": str(key)}
        try:
            restored = self._decode_dict_key(data)
        except (TypeError, ValueError) as exc:
            raise ValueError("dictionary key is not portable") from exc
        if not _same_key(key, restored):
            raise ValueError("dictionary key is not portable")
        return data

    @staticmethod
    def _decode_dict_key(data: dict[str, Any]) -> Any:
        if not isinstance(data, dict) or set(data) != {"kind", "text"} or not isinstance(data["text"], str):
            raise ValueError("invalid dictionary key declaration")
        kind, text = data["kind"], data["text"]
        if kind == "str":
            return text
        key: Any
        if kind == "tuple":
            try:
                key = ast.literal_eval(text)
                if not isinstance(key, tuple):
                    raise ValueError("expected a tuple")
                hash(key)
            except (SyntaxError, ValueError, TypeError) as exc:
                raise ValueError("cannot decode tuple key: expected a hashable Python literal tuple") from exc
        elif kind in ("int", "float"):
            try:
                key = int(text) if kind == "int" else float(text)
            except ValueError as exc:
                raise ValueError("invalid numeric dictionary key") from exc
            if isinstance(key, float) and math.isnan(key):
                raise ValueError("non-reflexive dictionary key")
        elif kind == "bool":
            key = text == "True"
        elif kind == "NoneType":
            key = None
        else:
            raise ValueError(f"dictionary key type {kind!r} is not portable")
        if str(key) != text:
            raise ValueError("noncanonical dictionary key")
        return key

    # ------------------------------------------------------------------
    # Decoding internals
    # ------------------------------------------------------------------

    def _decode_dict(self, items: list[Any]) -> dict[Any, Any]:
        encoded: dict[Any, Any] = {}
        for encoded_key, item in items:
            key = self._decode_dict_key(encoded_key)
            if key in encoded:
                raise ValueError("duplicate dictionary key")
            encoded[key] = item
        return {key: self._decode(item) for key, item in encoded.items()}

    def _decode(self, data: dict[str, Any]) -> Any:  # noqa: PLR0911
        kind = data.get("__kind")
        if kind == "none":
            return None
        if kind == "bool":
            return bool(data["value"])
        if kind == "str":
            return str(data["value"])
        if kind == "bytes":
            return _unb64(data["data_b64"])
        if kind == "int":
            return int(data["value"])
        if kind == "float":
            special = data.get("special")
            if special == "nan":
                return float("nan")
            if special == "inf":
                return float("inf")
            if special == "-inf":
                return float("-inf")
            return float(data["value"])
        if kind == "np_scalar":
            return self._decode_numpy_scalar(data)
        if kind == "seq":
            sequence = data.get("seq_kind")
            if self._portable_only and sequence not in ("list", "tuple"):
                raise ValueError("unsupported portable sequence type")
            items = [self._decode(v) for v in data["items"]]
            return tuple(items) if sequence == "tuple" else items
        if kind == "dict":
            return self._decode_dict(data["items"])
        if kind == "measurement_v1":
            return Measurement.restore(data["record"], self._decode(data["data"]))
        if kind in ("image_v1", "multiband_v1", "isophotes_v1", "kinemetry_v1"):
            return make_node(kind, self._decode(data["data"]))
        if kind in _VISUAL_VALUES:
            return make_node(kind, self._decode(data["data"]))
        if kind == "masked_array_v1":
            masked: Any = np.ma.array(
                self._decode(data["data"]),
                mask=self._decode(data["mask"]),
                fill_value=self._decode(data["fill"]),
                hard_mask=data["hard"],
                copy=False,
            )
            if "units" in data:
                from pynbody.units import Unit

                masked.units = Unit(data["units"])
            return masked
        if kind == "viz_hdf5_v1":
            raise ValueError("External visualization data requires an explicit HDF5Storage codec and directory.")
        if kind == "bin_field_v1":
            return make_node("saved_bins", data["grid"])["field"]
        if kind == "bins_v1":
            return make_node("saved_bins", data)
        if kind in ("array", "sim_array", "array_zlib_v1"):
            return self._decode_array(data, sim=kind == "sim_array" or "units" in data)
        if kind == "array_objects_v2":
            return self._decode_object_array(data)
        if kind == "structured_array_v1":
            return self._decode_structured_array(data)
        if kind == "external_file_ref_v1":
            if set(data) != {"__kind", "descriptor"}:
                raise ValueError("invalid external-file reference envelope fields")
            return ExternalFileRef._from_payload(data["descriptor"])
        if kind == "opaque":
            if self._portable_only:
                raise ValueError("opaque values are not portable")
            return pickle.loads(_unb64(data["pickle_b64"]))
        if kind == "unencoded":
            raise ValueError(f"value was stored unencoded ({data.get('type')}); cannot decode")
        raise ValueError(f"unknown encoded value kind: {kind!r}")

    def _decode_numpy_scalar(self, data: dict[str, Any]) -> Any:
        if "parts" in data:
            return _restore_extended_scalar(data)
        if "array" in data:
            return _scalar_from_array(self._decode(data["array"]))
        return _scalar_from_array(np.asarray(self._decode(data["value"]), dtype=data["dtype"]))

    def _decode_structured_array(self, data: dict[str, Any]) -> Any:
        raw = _unb64(data["data_b64"])
        with io.BytesIO(raw) as buffer:
            _check_structured_header(buffer)
            array = np.load(buffer, allow_pickle=False, max_header_size=_MAX_NPY_HEADER_SIZE)
        if not isinstance(array, np.ndarray) or array.dtype.fields is None or array.dtype.hasobject:
            raise ValueError("invalid structured-array payload")
        if "units" in data:
            from pynbody.array import SimArray

            return SimArray(array, units=data["units"])
        return array

    def _decode_object_array(self, data: dict[str, Any]) -> Any:
        shape = data.get("shape")
        items = data.get("items")
        if (
            not isinstance(shape, list)
            or any(type(n) is not int or n < 0 for n in shape)
            or not isinstance(items, list)
            or math.prod(shape) != len(items)
        ):
            raise ValueError("invalid object-array shape or element count")
        array = np.empty(tuple(shape), dtype=object)
        for index, item in enumerate(items):
            array.flat[index] = self._decode(item)
        if "units" in data:
            from pynbody.array import SimArray

            return SimArray(array, units=data["units"])
        return array

    def _decode_array(self, data: dict[str, Any], *, sim: bool) -> Any:
        dtype = np.dtype(data["dtype"])
        shape = tuple(int(s) for s in data["shape"])
        if dtype.hasobject or any(s < 0 for s in shape):
            raise ValueError("invalid array dtype or shape")
        size = math.prod(shape) * dtype.itemsize
        raw = _unb64(data["data_b64"])
        if data["__kind"] == "array_zlib_v1":
            stream = zlib.decompressobj()
            try:
                raw = stream.decompress(raw, size + 1)
            except (zlib.error, OverflowError) as exc:
                raise ValueError("invalid compressed array") from exc
            if not stream.eof or stream.unused_data:
                raise ValueError("invalid compressed array size or trailing data")
        if len(raw) != size:
            raise ValueError("array size does not match dtype and shape")
        arr = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        if sim:
            from pynbody.array import SimArray

            return SimArray(arr, units=data.get("units"))
        return arr
