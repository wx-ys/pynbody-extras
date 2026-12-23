"""The frozen definition shared by Database studies and detached tables."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping  # noqa: TC003 - runtime calculations annotation
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any
from uuid import UUID

from pynbodyext.calculate.interfaces import is_stable_sim_identity
from pynbodyext.calculate.result.signature import CalculatorSignature
from pynbodyext.calculate.store.base import RecordRef
from pynbodyext.calculate.store.identity import sim_identity_key

DEFINITION_SCHEMA = "pynbodyext.database.study/v1"
_TIMELINE_SCHEMA = "pynbodyext.database.study/v2"


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def json_object(data: Any, fields: str) -> dict[str, Any]:
    if type(data) is not dict or set(data) != set(fields.split()):
        raise ValueError(f"expected fields: {fields}")
    return data


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def check_uuid(value: str) -> None:
    if type(value) is not str or str(UUID(value)) != value:
        raise ValueError("expected a canonical database UUID")


def check_name(value: str) -> None:
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonempty name")


def check_hash(value: str) -> None:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a full SHA-256 hash")


def read_record_ref(data: Any) -> RecordRef:
    json_object(data, "schema sim_signature calculator_signature_hash version_id")
    ref = RecordRef.from_json(canonical_json(data))
    if data != json.loads(ref.to_json()):
        raise ValueError("noncanonical result reference")
    return ref


@dataclass(frozen=True, slots=True, eq=False)
class ObjectRef:
    """A typed exact input and its registered locator in one database namespace."""

    database_id: str
    signature: tuple[Any, ...]
    locator: tuple[str, ...]
    label: str

    def __post_init__(self) -> None:
        check_uuid(self.database_id)
        key = self.key
        check_name(self.label)
        if not is_stable_sim_identity(self.signature):
            raise ValueError("study inputs require stable identities")
        if type(self.locator) is not tuple or not all(type(x) is str and x for x in self.locator):
            raise ValueError("invalid object locator")
        if self.locator == ("input", key):
            return
        if len(self.locator) != 4 or self.locator[0] != "catalogue" or self.locator[2] not in ("halo", "subhalo"):
            raise ValueError("invalid object locator")

    @property
    def key(self) -> str:
        """Return the canonical key for the exact simulation identity of this study object."""
        return sim_identity_key(self.signature)

    def as_dict(self) -> dict[str, Any]:
        # Use the existing typed tuple encoding used by RecordRef.
        """Export the database namespace, typed input identity, locator and label."""
        address = json.loads(RecordRef(self.signature, "input").to_json())
        return {
            "database_id": self.database_id,
            "identity": address["sim_signature"],
            "locator": list(self.locator),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: Any) -> ObjectRef:
        """Validate the object reference mapping and restore its typed input identity and locator."""
        data = json_object(data, "database_id identity locator label")
        address = json.loads(RecordRef((), "input").to_json())
        address["sim_signature"] = data["identity"]
        if type(data["locator"]) is not list:
            raise ValueError("invalid object locator")
        return cls(data["database_id"], read_record_ref(address).sim_signature, tuple(data["locator"]), data["label"])

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, ObjectRef) and (self.database_id, self.key, self.locator, self.label) == (
            other.database_id,
            other.key,
            other.locator,
            other.label,
        )

    def __hash__(self) -> int:
        return hash((self.database_id, self.key, self.locator, self.label))


@dataclass(frozen=True, slots=True)
class Timeline:
    """Frozen SubLink coordinates. Only points without a gap correspond to Study rows."""

    project: str
    name: str
    revision: str
    points: tuple[tuple[int, int, str | None], ...]

    def __post_init__(self) -> None:
        for value in (self.project, self.name, self.revision):
            check_name(value)
        if not self.points:
            raise ValueError("empty Study timeline")
        previous = None
        for snap, number, reason in self.points:
            if type(snap) is not int or type(number) is not int or min(snap, number) < 0:
                raise ValueError("invalid timeline coordinate")
            if previous is not None and snap >= previous:
                raise ValueError("timeline snapshots must be strictly decreasing")
            if reason not in (None, "unbound_catalogue", "unregistered_subhalo", "unknown_membership"):
                raise ValueError("invalid timeline gap reason")
            previous = snap

    @property
    def snap_nums(self) -> tuple[int, ...]:
        """Return the snapshot numbers of all timeline points in branch order."""
        return tuple(snap for snap, _, _ in self.points)

    @property
    def subfind_ids(self) -> tuple[int, ...]:
        """Return Subfind identifiers in the same order as the timeline's snapshot numbers."""
        return tuple(number for _, number, _ in self.points)

    @classmethod
    def from_dict(cls, data: Any) -> Timeline:
        """Restore the named SubLink revision and validate its sequence of timeline points."""
        fields = json_object(data, "project name revision points")
        points = fields["points"]
        if type(points) is not list or any(type(p) is not list or len(p) != 3 for p in points):
            raise ValueError("invalid timeline points")
        return cls(fields["project"], fields["name"], fields["revision"], tuple((s, n, r) for s, n, r in points))


@dataclass(frozen=True, slots=True)
class _StudyColumns:
    """One operation's decoded signatures. Their payloads must not escape to later reads."""

    signatures: Mapping[str, CalculatorSignature]
    hashes: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _EncodedDefinition:
    """The same content embedded in a table and saved as canonical database text."""

    data: dict[str, Any]
    text: str
    digest: str


@dataclass(frozen=True, slots=True)
class StudyDefinition:
    database_id: str
    objects: tuple[ObjectRef, ...]
    columns: tuple[tuple[str, str], ...]
    timeline: Timeline | None = None

    def __post_init__(self) -> None:
        check_uuid(self.database_id)
        if any(obj.database_id != self.database_id for obj in self.objects):
            raise ValueError("study object belongs to another database")
        if len({obj.key for obj in self.objects}) != len(self.objects):
            raise ValueError("duplicate exact study input")
        if self.timeline is not None:
            available = [n for _, n, reason in self.timeline.points if reason is None]
            if len(available) != len(self.objects) or any(
                obj.locator[2:] != ("subhalo", sim_identity_key((number,)))
                for obj, number in zip(self.objects, available, strict=True)
            ):
                raise ValueError("timeline does not match the ordered Study subhalos")
        labels: set[str] = set()
        for label, text in self.columns:
            check_name(label)
            if label in labels:
                raise ValueError("duplicate study column")
            labels.add(label)
            signature = CalculatorSignature.from_json(text)
            if not signature.stable or text != signature.to_json(full=True):
                raise ValueError("study requires full, stable calculator signatures")

    @property
    def calculations(self) -> Mapping[str, CalculatorSignature]:
        """Return a read-only mapping from study column labels to calculator signatures."""
        return MappingProxyType({label: CalculatorSignature.from_json(text) for label, text in self.columns})

    @property
    def _labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.columns)

    def _columns(self) -> _StudyColumns:
        signatures = self.calculations
        return _StudyColumns(signatures, {label: sig.hash for label, sig in signatures.items()})

    def as_dict(self) -> dict[str, Any]:
        """Export the study's objects, column signatures and optional timeline under the appropriate schema."""
        return self._as_dict(self._columns())

    def _as_dict(self, columns: _StudyColumns) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema": DEFINITION_SCHEMA,
            "database_id": self.database_id,
            "objects": [obj.as_dict() for obj in self.objects],
            "columns": [
                {"label": label, "hash": columns.hashes[label], "signature": sig.as_dict(full=True)}
                for label, sig in columns.signatures.items()
            ],
        }

        if self.timeline is not None:
            axis = self.timeline
            data["schema"] = _TIMELINE_SCHEMA
            data["timeline"] = {
                "project": axis.project,
                "name": axis.name,
                "revision": axis.revision,
                "points": [list(point) for point in axis.points],
            }
        return data

    @property
    def id(self) -> str:
        """Return the SHA-256 digest of the canonical study definition."""
        return self._export().digest

    def _export(self, columns: _StudyColumns | None = None) -> _EncodedDefinition:
        data = self._as_dict(columns if columns is not None else self._columns())
        text = canonical_json(data)
        return _EncodedDefinition(data, text, hashlib.sha256(text.encode()).hexdigest())

    @classmethod
    def from_dict(cls, data: Any) -> StudyDefinition:
        """Validate the study schema and rebuild its inputs, calculator columns and optional timeline."""
        has_axis = isinstance(data, dict) and data.get("schema") == _TIMELINE_SCHEMA
        data = json_object(data, "schema database_id objects columns" + (" timeline" if has_axis else ""))
        if not (has_axis or data["schema"] == DEFINITION_SCHEMA) or any(
            type(data[axis]) is not list for axis in ("objects", "columns")
        ):
            raise ValueError("unsupported or invalid Study definition")
        columns = []
        for item in data["columns"]:
            entry = json_object(item, "label hash signature")
            signature = CalculatorSignature.from_dict(
                json_object(
                    entry["signature"], "schema payload stable constructible unstable_paths non_constructible_paths"
                )
            )
            if entry["hash"] != signature.hash or canonical_json(entry["signature"]) != canonical_json(
                signature.as_dict(full=True)
            ):
                raise ValueError("invalid Study calculator signature or hash")
            columns.append((entry["label"], signature.to_json(full=True)))
        timeline = Timeline.from_dict(data["timeline"]) if has_axis else None
        return cls(
            data["database_id"], tuple(ObjectRef.from_dict(obj) for obj in data["objects"]), tuple(columns), timeline
        )
