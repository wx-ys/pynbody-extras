"""Result-store interface, record model, and in-memory adapter.

This is the persistence seam for the future database-backed store.  A
:class:`ResultStore` persists a calculator :class:`Result` under a composite
identity: the simulation signature (which *which* snapshot/object the value
belongs to) plus the content-addressed calculator signature (which *what* was
computed).

The signature system is the source of the identity:

- ``sim_signature`` — a pluggable address tuple (see
  :mod:`~pynbodyext.calculate.runtime.sim_identity`), e.g. ``("sim",
  "/path/snap_103", "halo_0")``.
- ``calculator_signature`` — a :class:`CalculatorSignature` whose full sha256
  :attr:`~CalculatorSignature.hash` identifies the calculator independently of
  its textual representation, and whose JSON text allows reconstruction.

A record found under a hash is checked against the requested signature before it
is returned.  A persistent store refuses either half of a key that would mean
nothing in the next session: a calculator signature that is not
:attr:`~CalculatorSignature.stable` (for example, a recipe keyed by a process-local token),
and a session-only simulation identity (see
:mod:`~pynbodyext.calculate.runtime.sim_identity`).

:class:`ResultStore` is deliberately an abstract template: it implements the
high-level :meth:`ResultStore.store`, :meth:`ResultStore.fetch`,
:meth:`ResultStore.get`, :meth:`ResultStore.has`, and :meth:`ResultStore.delete`
in terms of six small abstract primitives (``_put``, ``_get_by_key``,
``_delete``, ``_list``, ``_get_version``, ``_list_versions``).  :class:`InMemoryResultStore` is the reference adapter;
a SQLAlchemy adapter in the same package implements the same primitives for a
relational database.
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from copy import copy
from dataclasses import dataclass, field, replace
from threading import RLock
from typing import TYPE_CHECKING, Any, ClassVar

from pynbodyext.calculate.interfaces import SESSION_TAG, is_stable_sim_identity
from pynbodyext.calculate.result._encoding import _canonical_identity, _canonical_payload
from pynbodyext.calculate.result.enums import NodeStatus
from pynbodyext.calculate.result.signature import CalculatorSignature, calculator_from_signature
from pynbodyext.util import unique_fields

from .codec import ValueCodec, external_outputs
from .identity import sim_identity_key

if TYPE_CHECKING:
    from pynbodyext.calculate.result.result import Result, ValueSummary

    from .catalog import SignatureCatalog

__all__ = [
    "RESULT_STORE_SCHEMA",
    "UnstableSignatureError",
    "UnstableSimIdentityError",
    "SignatureMismatchError",
    "RecordRef",
    "ResultRecord",
    "ResultStore",
    "InMemoryResultStore",
    "compute_calculator_key",
]

#: v4 adds immutable save versions; calculator keys remain full sha256.
RESULT_STORE_SCHEMA = "pynbodyext.result.store/v4"


class UnstableSignatureError(ValueError):
    """A persistent store was asked to key a record on a session-specific signature.

    See Also
    --------
    calculator_to_signature : Inspect the graph before saving.

    Notes
    -----
    Inspect `CalculatorSignature.unstable_paths`. Replace identity-based
    arguments with stable configuration or use a session-local store.

    Examples
    --------
    Check a callable-based recipe before selecting a persistent store.

    >>> from pynbodyext.calculate import LambdaProperty
    >>> from pynbodyext.properties import ParamSum
    >>> temporary = LambdaProperty(lambda sim: sim["mass"].sum())
    >>> assert not temporary.to_signature().stable
    >>> assert ParamSum("mass").to_signature().stable
    """


class UnstableSimIdentityError(ValueError):
    """A persistent store was asked to key a record on a session-only simulation identity.

    See Also
    --------
    InMemoryResultStore : Work with session-local identities.

    Notes
    -----
    Supply a repeatable input identity that distinguishes the snapshot
    and selection. A process-local object identity only supports temporary
    reuse.

    Examples
    --------
    Detect a session-only address before requesting persistence.

    >>> import pynbody
    >>> from pynbodyext.calculate import snapshot_identity
    >>> sim = pynbody.new(1)
    >>> assert snapshot_identity(sim)[0] == "session"
    """


class SignatureMismatchError(RuntimeError):
    """Stored identity, calculator signature or version differs from the request.

    See Also
    --------
    ResultRecord : Compare the complete signature with the requested key.

    Notes
    -----
    Check the stored version, input selection and calculator configuration.
    Recompute if the requested identity cannot be verified.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import InMemoryResultStore, RecordRef
    >>> from pynbodyext.calculate.store import SignatureMismatchError
    >>> store = InMemoryResultStore()
    >>> ref = store.store(calc.run(sim), sim_signature=("sim", "box"),
    ...                   calculator_signature=calc.to_signature())
    >>> wrong = RecordRef(("sim", "other"), ref.calculator_signature_hash, version_id=ref.version_id)
    >>> try:
    ...     _ = store.fetch(wrong)
    ... except SignatureMismatchError:
    ...     rejected = wrong.sim_signature
    >>> assert rejected != ref.sim_signature
    """


def _record_key(sim_signature: tuple[Any, ...], calculator_signature_hash: str) -> str:
    return f"{sim_identity_key(sim_signature)}::{calculator_signature_hash}"


def _tag_tuples(value: Any) -> Any:
    """Replace every ``tuple`` with a tagged dict so JSON preserves it.

    The stock JSON encoder serialises tuples as arrays *before* its ``default``
    hook runs, so ``default`` cannot rescue them.  Pre-walking the record and
    rewriting each tuple as ``{"__type": "tuple", "items": [...]}`` lets
    ``_json_object_hook`` restore them exactly.  Without this the nested codec
    payloads (which pair keys with values as tuples) and the provenance
    ``cache_key()`` structure silently degrade tuples to lists on round-trip.
    """
    if isinstance(value, tuple):
        return {"__type": "tuple", "items": [_tag_tuples(v) for v in value]}
    if isinstance(value, list):
        return [_tag_tuples(v) for v in value]
    if isinstance(value, dict):
        return {k: _tag_tuples(v) for k, v in value.items()}
    return value


def _json_object_hook(pairs: list[tuple[str, Any]]) -> Any:
    """Reject duplicate keys before restoring tuples tagged by :func:`_tag_tuples`."""
    data = unique_fields(pairs)
    if data.get("__type") == "tuple":
        return tuple(data["items"])
    return data


def compute_calculator_key(signature: CalculatorSignature) -> tuple[str, str]:
    """Return ``(hash, json_text)`` for a structured signature.

    The full sha256 hash is the content-addressed identity used as the lookup key;
    the JSON is retained so a loaded store entry can reconstruct the calculator,
    and so a hit can be checked against the signature that asked for it.

    Examples
    --------
    >>> from pynbodyext.calculate import compute_calculator_key
    >>> from pynbodyext.properties import ParamSum
    >>> signature = ParamSum("mass").to_signature()
    >>> key, text = compute_calculator_key(signature)
    >>> assert key == signature.hash and text == signature.to_json()
    """
    return (signature.hash, signature.to_json())


@dataclass(frozen=True, slots=True)
class RecordRef:
    """A cache address, or an immutable saved version when version_id is set.

    ``store()`` returns pinned versions; ``list_refs()`` returns current cache
    addresses. Pair either reference with its owning backend. ``id`` is optional
    backend-local metadata and is excluded from identity and JSON serialization.

    Examples
    --------
    >>> from pynbodyext.calculate import RecordRef
    >>> from pynbodyext.properties import ParamSum
    >>> key = ParamSum("mass").to_signature().hash
    >>> current = RecordRef(("sim", "box"), key)
    >>> pinned = RecordRef(current.sim_signature, key, version_id="v1")
    >>> assert current.cache_key == pinned.cache_key and current != pinned
    """

    sim_signature: tuple[Any, ...]
    calculator_signature_hash: str
    id: Any = None
    version_id: str | None = None

    def __post_init__(self) -> None:
        if self.version_id is not None and (not isinstance(self.version_id, str) or not self.version_id):
            raise ValueError("version_id must be a non-empty string or None")

    @property
    def cache_key(self) -> str:
        """The computation address, independent of any saved version."""
        return _record_key(self.sim_signature, self.calculator_signature_hash)

    @property
    def key(self) -> str:
        """The address including the saved version, when pinned."""
        if self.version_id is None:
            return self.cache_key
        return f"{self.cache_key}::version:{json.dumps(self.version_id)}"

    def to_json(self) -> str:
        """Serialize a reference for later use with the same backend."""
        sim_identity_key(self.sim_signature)  # validate types before serializing
        return json.dumps(
            _tag_tuples(
                {
                    "schema": "pynbodyext.result.ref/v1",
                    "sim_signature": self.sim_signature,
                    "calculator_signature_hash": self.calculator_signature_hash,
                    "version_id": self.version_id,
                }
            ),
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, text: str) -> RecordRef:
        """Restore a typed cache or version address; unknown schemas are rejected."""
        data = json.loads(text, object_pairs_hook=_json_object_hook)
        if not isinstance(data, dict) or data.get("schema") != "pynbodyext.result.ref/v1":
            raise ValueError("unsupported result-reference schema")
        ref = cls(data["sim_signature"], data["calculator_signature_hash"], version_id=data["version_id"])
        sim_identity_key(ref.sim_signature)
        if not isinstance(ref.calculator_signature_hash, str) or not ref.calculator_signature_hash:
            raise ValueError("calculator_signature_hash must be a non-empty string")
        return ref

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, RecordRef) and other.key == self.key


def _same_runtime_key(actual: tuple[Any, ...], expected: tuple[Any, ...]) -> bool:
    # Follow recipe equality: 2 and 2.0 agree, True and 1 differ, matching NaNs agree.
    return actual is expected or _canonical_payload(_canonical_identity(actual)) == _canonical_payload(
        _canonical_identity(expected)
    )


def _capture_write(result: Result) -> Result:
    """Detach the fields used by publication without duplicating scientific buffers."""
    captured = copy(result)
    captured.root = copy(captured.root)
    captured.provenance = copy(captured.provenance)
    captured.errors = list(captured.errors)
    captured.named = {name: replace(node, record=copy(node.record)) for name, node in captured.named.items()}
    captured._save_methods = captured._save_methods.copy()
    if type(captured.value) is dict:
        captured.value = captured.value.copy()
    return captured


@dataclass(slots=True)
class ResultRecord:
    """Self-describing, codec-encoded row for one stored result.

    Attributes
    ----------
    schema : str
        Encoding schema identifier.
    sim_signature : tuple[Any, ...]
        Identity of the input simulation or view.
    calculator_signature_hash : str
        Digest used for calculator lookup.
    calculator_signature_text : str
        Full encoded signature for verification.
    pretty_key : str or None
        Optional label for display.
    value : dict[str, Any]
        Codec payload for the public output.
    named : dict[str, dict[str, Any]] or None
        Optional payloads indexed by output name.
    provenance : dict[str, Any] or None
        Optional information on how the result was obtained.
    created_at : float
        Creation timestamp in seconds.
    version_id : str
        Unique saved version for a pinned read.

    See Also
    --------
    ResultStore : Store a result with its calculator and simulation identities.

    Notes
    -----
    The simulation identity and full calculator hash locate the current result. A version
    ID pins a particular save even after a refresh. Decode values with the corresponding
    codec and retain any external files needed by that version.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import ResultRecord, ValueCodec
    >>> codec = ValueCodec(portable_only=True)
    >>> row = ResultRecord.from_result(calc.run(sim), sim_signature=("sim", "box"),
    ...     calculator_signature=calc.to_signature(), codec=codec)
    >>> copy = ResultRecord.from_json(row.to_json())
    >>> assert copy.ref == row.ref and float(copy.to_result(codec).value) == 6
    """

    schema: str = RESULT_STORE_SCHEMA
    sim_signature: tuple[Any, ...] = ()
    calculator_signature_hash: str = ""
    calculator_signature_text: str = ""
    pretty_key: str | None = None
    value: dict[str, Any] = field(default_factory=dict)
    named: dict[str, dict[str, Any]] | None = None
    provenance: dict[str, Any] | None = None
    created_at: float = 0.0
    version_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    @property
    def ref(self) -> RecordRef:
        """The immutable reference to this saved record."""
        return RecordRef(self.sim_signature, self.calculator_signature_hash, version_id=self.version_id)

    @staticmethod
    def validate_write(
        result: Result, *, sim_signature: tuple[Any, ...], calculator_signature: CalculatorSignature
    ) -> tuple[Result, CalculatorSignature]:
        """Check a result against its intended address before registering metadata or encoding values.

        Parameters
        ----------
        result : Result
            Completed calculation or previously saved result with its execution provenance.
        sim_signature : tuple
            Typed input address. A session input may be assigned a stable alias.
        calculator_signature : CalculatorSignature
            Requested recipe, compared to the frozen execution identity.

        Returns
        -------
        Result
            Write copy with detached execution metadata, root mapping and named output slots.
        CalculatorSignature
            Executed recipe with its original parameter representation.

        Raises
        ------
        ValueError
            If execution failed, errors were collected or the address cannot be verified.

        Notes
        -----
        This check performs no storage operations. Keep the source stable while capturing
        it. Arrays and nested payloads are borrowed and must remain unchanged until saving
        finishes. A persistent backend also requires stable identities.

        Examples
        --------
        >>> import pynbody
        >>> from pynbodyext.calculate import ConstantProperty, ResultRecord
        >>> calc = ConstantProperty(2)
        >>> result = calc.run(pynbody.new(1))
        >>> captured, recipe = ResultRecord.validate_write(
        ...     result, sim_signature=result.provenance.sim_signature, calculator_signature=calc.to_signature()
        ... )
        >>> assert captured.value == 2 and recipe.hash == calc.to_signature().hash and result.store_ref is None
        """
        if result.publication_pending:
            raise ValueError("cannot publish a pending result, recover and fetch the confirmed version first")
        result = _capture_write(result)
        if result.root.status != NodeStatus.OK or result.errors:
            raise ValueError("cannot save a failed calculation or a partial result")
        source = result.provenance
        if source is None or not source.calculator_signature_text or not source.sim_signature:
            raise ValueError("cannot save a result without execution provenance")

        # The live calculator can change after execution. Equal recipe identities can
        # also have different JSON (e.g. 2 and 2.0). Keep the original representation.
        executed = calculator_signature
        if source.calculator_signature_text != calculator_signature.to_json():
            executed = CalculatorSignature.from_json(source.calculator_signature_text)
            if not executed.same_identity(calculator_signature):
                raise ValueError("calculator signature conflicts with execution provenance")
            if calculator_signature.stable and not executed.stable:
                raise UnstableSignatureError("cannot promote a session-specific calculator signature")
        if source.calculator_signature_hash != executed.hash:
            raise ValueError("calculator hash conflicts with execution provenance")

        # On reload, text and hash come from the record address. The runtime key
        # independently identifies the original run, even in a misaddressed old record.
        runtime_key = executed.cache_key()
        if not _same_runtime_key(source.calculator_signature, runtime_key):
            raise ValueError("calculator signature conflicts with the original runtime key")
        root_key = (source.calculator_signature_hash,) if result.from_store else runtime_key
        if not _same_runtime_key(result.root.signature, root_key):
            raise ValueError("calculator signature conflicts with the execution root")

        origin = sim_identity_key(source.sim_signature)
        if result._execution_input is None or sim_identity_key(result._execution_input) != origin:
            raise ValueError("execution input conflicts with provenance")
        if result.from_store:
            # Saving again can advance the receipt version at the same address.
            # Only the original pin identifies where this measurement came from.
            pin, latest = result._source_ref, result.store_ref
            if pin is None or latest is None or pin.version_id is None or latest.version_id is None:
                raise ValueError("a stored result requires pinned source and destination receipts")
            if pin.cache_key != latest.cache_key:
                raise ValueError("saved receipt conflicts with the original input address")
        elif result._save_input is not None and sim_identity_key(result._save_input.signature) != origin:
            raise ValueError("captured input conflicts with execution provenance")
        if result.store_ref is not None and result.store_ref.cache_key != _record_key(
            sim_signature, source.calculator_signature_hash
        ):
            raise ValueError("requested address conflicts with the saved receipt")
        if origin != sim_identity_key(sim_signature):
            # An explicit stable alias for a session input keeps both identities.
            if source.sim_signature[0] != SESSION_TAG or not is_stable_sim_identity(sim_signature):
                raise ValueError("input identity conflicts with execution provenance")
        return result, executed

    @classmethod
    def from_result(
        cls,
        result: Result,
        *,
        sim_signature: tuple[Any, ...],
        calculator_signature: CalculatorSignature,
        codec: ValueCodec,
        pretty_key: str | None = None,
        created_at: float | None = None,
    ) -> ResultRecord:
        """Encode a live :class:`Result` into a storeable record."""
        result, calculator_signature = cls.validate_write(
            result, sim_signature=sim_signature, calculator_signature=calculator_signature
        )
        hash_, text = compute_calculator_key(calculator_signature)
        if pretty_key is None:
            pretty_key = calculator_signature.pretty()

        provenance: dict[str, Any] | None = None
        if result.provenance is not None:
            provenance = {
                "calculator_signature": list(result.provenance.calculator_signature),
                "sim_signature": list(result.provenance.sim_signature),
                "started_at": float(result.provenance.started_at),
                "finished_at": result.provenance.finished_at,
            }
            if result.provenance.execution_limits:
                provenance["execution_limits"] = [list(limit) for limit in result.provenance.execution_limits]

        value = codec.encode_result(result.value)
        # FULL keeps a named view of each output. Reuse grids and external
        # products already present in the root, including in nested pipelines.
        shared: set[str] = set()
        if result.named:
            shared.update(path[0] for path, _ in codec.bin_outputs(value) if path)
            shared.update(path[0] for path, _ in external_outputs(value) if path)
        named: dict[str, dict[str, Any]] = {}
        for name, node in result.named.items():
            if node.record.stored_value:
                if name in shared and result.value.get(name) is node.record.value:
                    named[name] = {"__kind": "root_item_v1"}
                else:
                    named[name] = codec.encode_result(node.record.value)

        return cls(
            schema=RESULT_STORE_SCHEMA,
            sim_signature=tuple(sim_signature),
            calculator_signature_hash=hash_,
            calculator_signature_text=text,
            pretty_key=pretty_key,
            value=value,
            named=named or None,
            provenance=provenance,
            created_at=created_at if created_at is not None else time.time(),
        )

    def to_result(self, codec: ValueCodec, *, calculator: Any = None, rebuild_calculator: bool = True) -> Result:
        """Reconstruct a :class:`Result` from a stored record.

        *calculator* is attached as ``result.calculator`` when the caller already
        holds the live node (a cache hit during a run); otherwise it is rebuilt
        from the stored signature text when possible, unless rebuild_calculator is false.
        """
        return self._to_result(
            codec, self.calculator_signature_text, calculator=calculator, rebuild_calculator=rebuild_calculator
        )

    def _to_result(
        self,
        codec: ValueCodec,
        signature: CalculatorSignature | str,
        *,
        calculator: Any = None,
        rebuild_calculator: bool = True,
    ) -> Result:
        from pynbodyext.calculate.result.enums import BuiltinKinds
        from pynbodyext.calculate.result.result import NodeRecord, PerfSummary, ProvenanceInfo, Result, ResultNode

        if calculator is not None:
            recorded = CalculatorSignature.from_json(signature) if isinstance(signature, str) else signature
            if not recorded.same_identity(calculator._checked_signature()):
                raise SignatureMismatchError("supplied calculator differs from the recorded measurement")
        value = codec.decode(self.value)

        named: dict[str, ResultNode] = {}
        # A user label can itself look like a generated ID. Keep reconstructed
        # node handles distinct across records and outside the output namespace.
        prefix = f"stored:{self.version_id}:"
        while any(name.startswith(prefix) for name in self.named or ()):
            prefix += ":"
        for index, (name, encoded) in enumerate((self.named or {}).items(), start=2):
            if encoded == {"__kind": "root_item_v1"}:
                if type(value) is not dict or name not in value:
                    raise ValueError(f"missing named root output {name!r}")
                decoded = value[name]
            else:
                decoded = codec.decode(encoded)
            named[name] = ResultNode(
                node_id=f"{prefix}{index}",
                kind=BuiltinKinds.CALCULATOR,
                signature=(self.calculator_signature_hash,),
                status=NodeStatus.OK,
                name=name,
                display_name=name,
                record=NodeRecord(value=decoded, stored_value=True, value_summary=_value_summary(decoded)),
            )

        root = ResultNode(
            node_id=f"{prefix}1",
            kind=BuiltinKinds.CALCULATOR,
            signature=(self.calculator_signature_hash,),
            status=NodeStatus.OK,
            name=self.pretty_key,
            display_name=self.pretty_key,
            record=NodeRecord(value=value, stored_value=True, value_summary=_value_summary(value)),
        )

        nodes = {root.node_id: root}
        nodes.update((node.node_id, node) for node in named.values())

        provenance: ProvenanceInfo | None = None
        if self.provenance is not None:
            provenance = ProvenanceInfo(
                calculator_signature=tuple(self.provenance.get("calculator_signature", ()) or ()),
                sim_signature=tuple(self.provenance.get("sim_signature", self.sim_signature) or self.sim_signature),
                started_at=float(self.provenance.get("started_at", 0.0)),
                finished_at=self.provenance.get("finished_at"),
                execution_limits=tuple(
                    (operation, digest, name, value)
                    for operation, digest, name, value in self.provenance.get("execution_limits", ())
                ),
                calculator_signature_text=self.calculator_signature_text,
                calculator_signature_hash=self.calculator_signature_hash,
            )

        if rebuild_calculator and calculator is None and signature:
            try:
                calculator = calculator_from_signature(signature)
            except Exception:
                # Not all signature texts are reconstructible (e.g. non-constructible
                # or external-dependency calculators); degrade to a missing ref.
                calculator = None

        return Result(
            value=value,
            root=root,
            nodes=nodes,
            named=named,
            calculator=calculator,
            provenance=provenance,
            perf_summary=PerfSummary(),
            from_store=True,
            store_ref=self.ref,
            _source_ref=self.ref,
            _execution_input=provenance.sim_signature if provenance is not None else None,
        )

    def to_json(self) -> str:
        """Serialize the whole record to a JSON string.

        Values are already encoded. Named grids shared with the root may
        use a root_item_v1 reference. Only the signature tuple needs a
        scalar conversion.
        """
        return json.dumps(
            _tag_tuples(
                {
                    "schema": self.schema,
                    "sim_signature": list(self.sim_signature),
                    "calculator_signature_hash": self.calculator_signature_hash,
                    "calculator_signature_text": self.calculator_signature_text,
                    "pretty_key": self.pretty_key,
                    "value": self.value,
                    "named": self.named,
                    "provenance": self.provenance,
                    "created_at": self.created_at,
                    "version_id": self.version_id,
                }
            ),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    @classmethod
    def from_json(cls, text: str) -> ResultRecord:
        """Reconstruct a record from the output of :meth:`to_json`."""
        data = json.loads(text, object_pairs_hook=_json_object_hook)
        if not isinstance(data, dict) or data.get("schema") != RESULT_STORE_SCHEMA:
            raise ValueError("unsupported result-store schema; expected " + RESULT_STORE_SCHEMA)
        if not isinstance(data.get("version_id"), str) or not data["version_id"]:
            raise ValueError("result-store record requires a non-empty version_id")
        return cls(
            schema=data["schema"],
            sim_signature=tuple(data.get("sim_signature", ())),
            calculator_signature_hash=data.get("calculator_signature_hash", ""),
            calculator_signature_text=data.get("calculator_signature_text", ""),
            pretty_key=data.get("pretty_key"),
            value=data.get("value") or {},
            named=data.get("named"),
            provenance=data.get("provenance"),
            created_at=float(data.get("created_at", 0.0)),
            version_id=data["version_id"],
        )


def _value_summary(value: Any) -> ValueSummary:
    """Build a compact :class:`ValueSummary` for a decoded value."""
    import numpy as np

    from pynbodyext.calculate.result.result import ValueSummary

    py_type = type(value).__name__
    if isinstance(value, np.ndarray):
        units = getattr(value, "units", None)
        return ValueSummary(
            python_type=py_type,
            shape=tuple(value.shape),
            dtype=str(value.dtype),
            units=None if units is None else str(units),
        )
    return ValueSummary(python_type=py_type)


@dataclass(frozen=True, slots=True)
class _VerifiedRecord:
    """Keep the stored signature with its record for this read only."""

    record: ResultRecord
    signature: CalculatorSignature

    def to_result(self, codec: ValueCodec, **options: Any) -> Result:
        # A custom record owns its conversion and receives the original caller's arguments.
        if type(self.record).to_result is not ResultRecord.to_result:
            return self.record.to_result(codec, **options)
        return self.record._to_result(codec, self.signature, **options)


class ResultStore(ABC):
    """Abstract persistence seam keyed on simulation + calculator identity.

    Concrete adapters implement ``_put``, ``_get_by_key``, ``_delete``,
    ``_list``, ``_get_version`` and ``_list_versions``; everything else (encoding a :class:`Result`, decoding it back,
    deriving the content-addressed key, checking a hit) is shared here.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(2)
    >>> sim["mass"] = [2., 4.]
    >>> calc = ParamSum("mass")
    >>> from pynbodyext.calculate import InMemoryResultStore
    >>> store = InMemoryResultStore()
    >>> ref = store.store(calc.run(sim), sim_signature=("sim", "box"),
    ...                   calculator_signature=calc.to_signature())
    >>> assert ref.version_id and float(store.fetch(ref).value) == 6
    """

    #: Whether records outlive the Python process.  A persistent store refuses
    #: calculator signatures that are not stable across sessions.
    persistent: ClassVar[bool] = True

    def __init__(self, codec: ValueCodec | None = None) -> None:
        self.codec = codec or ValueCodec()

    # ------------------------------------------------------------------
    # Public, shared API
    # ------------------------------------------------------------------

    def store(
        self,
        result: Result,
        *,
        sim_signature: tuple[Any, ...],
        calculator_signature: CalculatorSignature,
        pretty_key: str | None = None,
    ) -> RecordRef:
        """Append an immutable version and update the current cache atomically.

        Returns a pinned reference. Each save creates a new version, even when
        values are identical. Historical versions are retained after deletion.
        A successful null value is valid. A session input may be given an
        explicit stable alias while retaining its original provenance.

        Raises
        ------
        ValueError
            If the run failed, collected errors, lacks execution provenance
            or conflicts with the requested address or a saved receipt.
        UnstableSignatureError
            If the store is :attr:`persistent` and the signature is not
            :attr:`~CalculatorSignature.stable`.
        """
        if self.persistent and not is_stable_sim_identity(tuple(sim_signature)):
            raise UnstableSimIdentityError(
                f"cannot persist a result keyed on a session-only simulation identity {tuple(sim_signature)!r}. "
                "Use a snapshot loaded from a file with no transformation applied outside the calculator "
                "(see runtime.sim_identity.snapshot_identity), or pass a stable sim_identity provider."
            )
        if self.persistent and not calculator_signature.stable:
            paths = ", ".join(calculator_signature.unstable_paths) or "unknown"
            raise UnstableSignatureError(
                f"cannot persist a result keyed on a session-specific signature ({calculator_signature.pretty()}); "
                f"identified only within this session at: {paths}. Give the calculator a stable identity "
                "(dataclass parameters or signature_payload()) instead of a lambda or an opaque object."
            )
        record = ResultRecord.from_result(
            result,
            sim_signature=sim_signature,
            calculator_signature=calculator_signature,
            codec=self.codec,
            pretty_key=pretty_key,
        )
        return self._put(record)

    def fetch(self, ref: RecordRef) -> Result:
        """Read an exact saved version, or the current result for an unpinned ref.

        Read from a trusted store. Rebuilding its calculator may import Python
        classes and execute their constructors or reconstruction hooks.
        """
        return self._require_ref(ref).to_result(self.codec)

    def _require_ref(self, ref: RecordRef, expected: CalculatorSignature | None = None) -> _VerifiedRecord:
        verified = self._read_ref(ref, expected)
        if verified is None:
            raise KeyError(f"no stored result for {ref.key!r}")
        return verified

    def _read_ref(self, ref: RecordRef, expected: CalculatorSignature | None = None) -> _VerifiedRecord | None:
        record = (
            self._get_by_key(ref.sim_signature, ref.calculator_signature_hash)
            if ref.version_id is None
            else self._get_version(ref.version_id)
        )
        if record is None:
            return None
        if record.ref.cache_key != ref.cache_key or (
            ref.version_id is not None and record.version_id != ref.version_id
        ):
            raise SignatureMismatchError("stored record does not match the requested identity/version")
        if not record.calculator_signature_text:
            raise SignatureMismatchError("stored record is missing its calculator signature text")
        signature = CalculatorSignature.from_json(record.calculator_signature_text)
        if signature.hash != ref.calculator_signature_hash:
            raise SignatureMismatchError("stored signature text does not match the requested hash")
        if expected is not None and not signature.same_identity(expected):
            raise SignatureMismatchError(
                f"record {record.calculator_signature_hash[:12]}... was stored for {signature.pretty()!r}, "
                f"not for {expected.pretty()!r}"
            )
        return _VerifiedRecord(record, signature)

    def _lookup_signature(
        self, sim_signature: tuple[Any, ...], signature: CalculatorSignature
    ) -> _VerifiedRecord | None:
        return self._read_ref(RecordRef(tuple(sim_signature), signature.hash), signature)

    def get(
        self, *, sim_signature: tuple[Any, ...], calculator_signature: CalculatorSignature, calculator: Any = None
    ) -> Result | None:
        """Return the stored result for an identity, or ``None`` on a miss.

        *calculator*, when given, becomes ``result.calculator`` instead of a node
        rebuilt from the stored signature.
        """
        verified = self._lookup_signature(sim_signature, calculator_signature)
        return None if verified is None else verified.to_result(self.codec, calculator=calculator)

    def has(self, *, sim_signature: tuple[Any, ...], calculator_signature: CalculatorSignature) -> bool:
        """Whether a result already exists for an identity."""
        return self._lookup_signature(sim_signature, calculator_signature) is not None

    def delete(self, ref: RecordRef) -> bool:
        """Invalidate current cache, retaining history; pinned refs must be current."""
        return self._delete(ref)

    def list_refs(self, *, sim_signature: tuple[Any, ...] | None = None) -> list[RecordRef]:
        """List current cache addresses, optionally filtered by simulation identity."""
        return self._list(sim_signature)

    def list_versions(self, ref: RecordRef) -> list[RecordRef]:
        """List pinned historical versions of an address in insertion order."""
        return self._list_versions(ref)

    def catalog(self) -> SignatureCatalog:
        """A :class:`~pynbodyext.calculate.store.catalog.SignatureCatalog` of current cached calculators.

        Each record carries the signature it was stored under, so the store can
        say which calculators it holds results for, rebuild them, and describe a
        key it returns.  Entries carry no label; a sample table, or the caller,
        labels the ones it uses.
        """
        from .catalog import SignatureCatalog

        catalog = SignatureCatalog()
        seen: set[str] = set()
        for ref in self.list_refs():
            if ref.calculator_signature_hash in seen:
                continue
            seen.add(ref.calculator_signature_hash)
            verified = self._read_ref(ref)
            if verified is not None:
                catalog.add(verified.signature)
        return catalog

    def sim_signatures(self) -> list[tuple[Any, ...]]:
        """Simulation identities in the current cache, in backend listing order."""
        out: dict[str, tuple[Any, ...]] = {}
        for ref in self.list_refs():
            out.setdefault(sim_identity_key(ref.sim_signature), ref.sim_signature)
        return list(out.values())

    def __contains__(self, ref: RecordRef) -> bool:
        return self._read_ref(ref) is not None

    def load(self, *, sim_signature: tuple[Any, ...], calculator_signature_text: str) -> Result | None:
        """Load a stored result by simulation identity + calculator signature text.

        This is the persistence counterpart to :meth:`store` built on the
        two-field ``(pretty_key, signature_text)`` pattern: given the signature
        text, the stored :class:`Result` is returned with a reconstructed,
        runnable ``result.calculator`` attached (the recipe and its outcome in a
        single object), or ``None`` on a miss.

        The text is deserialized into a :class:`CalculatorSignature` so the
        content-addressed hash can be derived (matching the one recorded at
        :meth:`store` time) to locate the record; the calculator is then rebuilt
        from the record's own ``calculator_signature_text`` via
        :func:`calculator_from_signature`. Read from a trusted store because
        rebuilding the recipe may import classes and execute their constructors.

        Returns
        -------
        Result | None
            The stored result, with ``result.calculator`` set, or ``None`` when
            no record exists for the identity.
        """
        signature = CalculatorSignature.from_json(calculator_signature_text)
        verified = self._lookup_signature(sim_signature, signature)
        return None if verified is None else verified.to_result(self.codec)

    # ------------------------------------------------------------------
    # Adapter primitives
    # ------------------------------------------------------------------

    @abstractmethod
    def _put(self, record: ResultRecord) -> RecordRef: ...

    @abstractmethod
    def _get_by_key(self, sim_signature: tuple[Any, ...], calculator_signature_hash: str) -> ResultRecord | None: ...

    @abstractmethod
    def _delete(self, ref: RecordRef) -> bool: ...

    @abstractmethod
    def _list(self, sim_signature: tuple[Any, ...] | None) -> list[RecordRef]: ...

    @abstractmethod
    def _get_version(self, version_id: str) -> ResultRecord | None: ...

    @abstractmethod
    def _list_versions(self, ref: RecordRef) -> list[RecordRef]: ...


class InMemoryResultStore(ResultStore):
    """Reference :class:`ResultStore` adapter backed by ``dict``.

    Lives as long as the process, so it accepts session-specific signatures too.

    See Also
    --------
    ResultRecord : Inspect the encoded representation of a saved result.

    Examples
    --------
    >>> import pynbody
    >>> from pynbodyext.properties import ParamSum
    >>> sim = pynbody.new(star=2)
    >>> sim["mass"][:] = [2, 3]
    >>> result = ParamSum("mass").run(sim)
    >>> from pynbodyext.calculate.store.base import InMemoryResultStore
    >>> from pynbodyext.calculate.result.signature import calculator_to_signature
    >>> store = InMemoryResultStore()
    >>> signature = calculator_to_signature(ParamSum("mass"))
    >>> ref = store.store(result, sim_signature=("demo",), calculator_signature=signature)
    >>> assert ref.version_id and len(store.list_versions(ref)) == 1
    """

    persistent: ClassVar[bool] = False

    def __init__(self, codec: ValueCodec | None = None) -> None:
        super().__init__(codec)
        self._records: dict[str, ResultRecord] = {}
        self._versions: dict[str, str] = {}
        self._history: dict[str, list[RecordRef]] = {}
        self._lock = RLock()

    def _put(self, record: ResultRecord) -> RecordRef:
        key = _record_key(record.sim_signature, record.calculator_signature_hash)
        encoded = record.to_json()
        current = ResultRecord.from_json(encoded)
        ref = current.ref
        with self._lock:
            if current.version_id in self._versions:
                raise ValueError("a saved result version cannot be overwritten")
            prior = self._records.get(key)
            size = len(self._history.get(key, ()))
            try:
                self._versions[current.version_id] = encoded
                self._history.setdefault(key, []).append(ref)
                self._records[key] = current
            except BaseException:
                self._versions.pop(current.version_id, None)
                if size:
                    del self._history[key][size:]
                else:
                    self._history.pop(key, None)
                if prior is None:
                    self._records.pop(key, None)
                else:
                    self._records.update({key: prior})
                raise
        return ref

    def _get_by_key(self, sim_signature: tuple[Any, ...], calculator_signature_hash: str) -> ResultRecord | None:
        with self._lock:
            current = self._records.get(_record_key(tuple(sim_signature), calculator_signature_hash))
        # The cache selects a version; its metadata is not the saved payload.
        # Resolve through history just as the SQL adapter joins its version table.
        return None if current is None else self._get_version(current.version_id)

    def _delete(self, ref: RecordRef) -> bool:
        with self._lock:
            current = self._records.get(ref.cache_key)
            if current is None or (ref.version_id is not None and current.version_id != ref.version_id):
                return False
            del self._records[ref.cache_key]
        return True

    def _get_version(self, version_id: str) -> ResultRecord | None:
        with self._lock:
            encoded = self._versions.get(version_id)
        return None if encoded is None else ResultRecord.from_json(encoded)

    def _list_versions(self, ref: RecordRef) -> list[RecordRef]:
        with self._lock:
            return list(self._history.get(ref.cache_key, ()))

    def _list(self, sim_signature: tuple[Any, ...] | None) -> list[RecordRef]:
        refs: list[RecordRef] = []
        requested = None if sim_signature is None else sim_identity_key(tuple(sim_signature))
        with self._lock:
            records = tuple(self._records.values())
        for record in records:
            if requested is not None and sim_identity_key(record.sim_signature) != requested:
                continue
            refs.append(RecordRef(record.sim_signature, record.calculator_signature_hash))
        return refs
