"""Versioned root-relative selection definitions; no SQL or alternate executor."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.family import get_family

from pynbodyext.calculate.nodes.filters import FilterBase
from pynbodyext.calculate.result.signature import SIGNATURE_SCHEMA, CalculatorSignature, calculator_from_signature

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .loading import LoadedInput

SELECTION_SCHEMA = "pynbodyext.orm.selection/v1"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate selection JSON field {key!r}")
        result[key] = value
    return result


def _has_scoped_transform(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("node") == "scoped":
            scope = value.get("scope")
            if not isinstance(scope, dict):
                raise ValueError("selection filter has an invalid scope definition")
            if scope.get("transforms"):
                return True
        return any(_has_scoped_transform(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_scoped_transform(item) for item in value)
    return False


def _filter(signature_data: Any) -> FilterBase:
    fields = {"schema", "payload", "constructible", "stable", "non_constructible_paths", "unstable_paths"}
    if (
        not isinstance(signature_data, dict)
        or set(signature_data) != fields
        or signature_data["schema"] != SIGNATURE_SCHEMA
        or any(type(signature_data[key]) is not bool for key in ("stable", "constructible"))
        or any(
            type(signature_data[key]) is not list or any(type(path) is not str for path in signature_data[key])
            for key in ("non_constructible_paths", "unstable_paths")
        )
    ):
        raise ValueError("selection filter requires a complete versioned calculator signature")
    signature = CalculatorSignature.from_dict(signature_data)
    if not signature.stable or not signature.constructible:
        raise ValueError("selection filter must be stable and constructible")
    if _has_scoped_transform(signature.payload):
        raise ValueError("selection filters must evaluate in original coordinates without scoped transforms")
    calculator = calculator_from_signature(signature)
    if not isinstance(calculator, FilterBase):
        raise TypeError("selection filter requires a FilterBase calculator")
    rebuilt = calculator.to_signature()
    if not rebuilt.stable or not rebuilt.constructible or not rebuilt.same_identity(signature):
        raise ValueError("selection filter signature cannot be stably reconstructed")
    return calculator


def _definition(text: str) -> dict[str, Any]:
    data = json.loads(text, object_pairs_hook=_unique_fields)
    if not isinstance(data, dict) or data.get("schema") != SELECTION_SCHEMA:
        raise ValueError("unsupported selection schema")
    kind = data.get("kind")
    if type(kind) is not str:
        raise ValueError("selection kind must be a string")
    field = {"indices": "indices", "family": "family", "filter": "calculator_signature"}.get(kind)
    fields = {"schema", "kind", field}
    if kind == "indices" and "family" in data:
        if type(data["family"]) is not str or not data["family"].strip():
            raise ValueError("selection family requires a nonempty string")
        fields.add("family")
    if field is None or set(data) != fields:
        raise ValueError("invalid selection kind or definition fields")
    value = data[field]
    if kind == "indices":
        if type(value) is not list or any(type(index) is not int or index < 0 for index in value):
            raise ValueError("selection indices require a list of nonnegative built-in integers")
    elif kind == "family":
        if type(value) is not str or not value.strip():
            raise ValueError("selection family requires a nonempty string")
    else:
        calculator = _filter(value)
        data[field] = calculator.to_signature().as_dict(full=True)
    return data


@dataclass(frozen=True, slots=True)
class SelectionSpec:
    """A copied, immutable replay definition for an untransformed root snapshot.

    Indices preserve order and duplicates within root family-block ordering;
    cross-block reordering is rejected, never sorted. A family must exist in
    the loaded root. Filters use the existing stable, constructible CalculatorSignature;
    scoped transforms are excluded so selection uses original coordinates.

    Parameters
    ----------
    _text : str
        Canonical versioned JSON. Prefer the indices, family, filter or from_json
        constructors.

    Returns
    -------
    SelectionSpec
        Replay definition independent of a live particle mask.

    See Also
    --------
    AnalysisRepository.register_selection : Register a definition against a loaded root.
    LoadedInput : Supply a validated input to materialize.

    Notes
    -----
    Index bounds and family ordering depend on the loaded snapshot. A serializable
    definition alone cannot verify that the same particles are present in a later file.

    Examples
    --------
    >>> from pynbodyext.orm import SelectionSpec
    >>> chosen = [1, 0, 1]
    >>> selection = SelectionSpec.indices(chosen)
    >>> chosen.clear()
    >>> assert SelectionSpec.from_json(selection.to_json()) == SelectionSpec.indices([1, 0, 1])
    """

    _text: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "_text", _json(_definition(self._text)))

    @classmethod
    def indices(cls, indices: list[int], *, family: str | None = None) -> SelectionSpec:
        """Copy ordered root indices, optionally requiring family-specific field access."""
        if type(indices) is not list or any(type(index) is not int or index < 0 for index in indices):
            raise ValueError("selection indices require a list of nonnegative built-in integers")
        data: dict[str, Any] = {"schema": SELECTION_SCHEMA, "kind": "indices", "indices": indices}
        if family is not None:
            data["family"] = family
        return cls(_json(data))

    @classmethod
    def family(cls, family: str) -> SelectionSpec:
        """Select a named family, failing if it is absent from the loaded root."""
        return cls(_json({"schema": SELECTION_SCHEMA, "kind": "family", "family": family}))

    @classmethod
    def filter(cls, calculator: FilterBase) -> SelectionSpec:
        """Copy a stable, reconstructible filter without evaluating it."""
        if not isinstance(calculator, FilterBase):
            raise TypeError("selection filter requires a FilterBase calculator")
        return cls(
            _json(
                {
                    "schema": SELECTION_SCHEMA,
                    "kind": "filter",
                    "calculator_signature": calculator._checked_signature().as_dict(full=True),
                }
            )
        )

    def to_json(self) -> str:
        """Return the complete canonical versioned definition."""
        return self._text

    @classmethod
    def from_json(cls, text: str) -> SelectionSpec:
        """Validate schema, fields and reconstructibility without evaluating."""
        return cls(text)

    def materialize(self, loaded: LoadedInput) -> SimSnap:
        """Evaluate once against a previously validated root; never cache a mask."""
        data = json.loads(self._text)
        root = loaded.sim
        if data["kind"] == "indices":
            return materialize_indices(root, data["indices"], family=data.get("family"))
        if data["kind"] == "family":
            family = get_family(data["family"], create=False)
            if family not in root.families():
                raise ValueError(f"selection family {data['family']!r} is absent from root")
            return root[family]
        result = _filter(data["calculator_signature"]).run(root, sim_identity=loaded.sim_identity)
        if result.errors:
            raise ValueError(f"selection filter failed: {result.errors}")
        mask = np.asarray(result.value)
        if mask.dtype != np.bool_ or mask.ndim != 1 or len(mask) != len(root):
            raise ValueError("selection filter mask must be one-dimensional boolean with root particle count length")
        return root[mask]


def materialize_indices(root: SimSnap, indices: list[int] | tuple[int, ...], *, family: str | None = None) -> SimSnap:
    """Build an exact view from decoded indices, preserving order and duplicates."""
    count = len(root)
    if any(type(i) is not int or not 0 <= i < count for i in indices):
        raise ValueError("selection index is out of range for root particle count")
    positions = np.asarray(indices, dtype=np.int64)
    # Pynbody needs contiguous family slices in root order (ADR-016).
    families = root.families()
    if len(families) > 1:
        boundaries = np.cumsum([len(root[family]) for family in families])
        family_indices = np.searchsorted(boundaries, positions, side="right")
        if np.any(np.diff(family_indices) < 0):
            raise ValueError("selection indices must follow root family-block order; cross-block reordering is unsupported")
    view = root[positions]
    if family is not None:
        requested = get_family(family, create=False)
        if requested not in families:
            raise ValueError("selection family is absent from root")
        view = view[requested]
        if len(view) != len(positions):
            raise ValueError("selection indices are not wholly in the requested family")
    return view


def descriptor_key(
    root_input_id: int, expected_count: int, spec: SelectionSpec, *, view_signature: tuple[Any, ...] | None = None
) -> str:
    """Hash the replay definition, retaining historical descriptors for pinned reads.

    A subset declares its field access independently of its index digest.
    Re-evaluating a changed filter must still detect a different set of rows.
    """
    if type(expected_count) is not int or expected_count < 0:
        raise ValueError("selection expected_count must be a nonnegative root particle count")
    definition = json.loads(spec.to_json())
    descriptor = {
        "root_input_id": root_input_id,
        "expected_count": expected_count,
        "schema": SELECTION_SCHEMA,
        "definition": definition,
    }
    if view_signature is not None:
        from pynbodyext.calculate.store.identity import sim_identity_key

        from .loading import parse_input_identity

        parsed = parse_input_identity(view_signature)
        if parsed.kind == "halo":
            descriptor["halo_identity"] = sim_identity_key(view_signature)
        elif parsed.kind == "subset":
            if not parsed.legacy_subset:
                descriptor["field_access"] = parsed.family
                if definition["kind"] == "indices" and definition.get("family") != parsed.family:
                    raise ValueError("selection definition conflicts with the view's family")
        else:
            raise ValueError("a selection descriptor requires a view signature")
    return hashlib.sha256(_json(descriptor).encode("utf-8")).hexdigest()
