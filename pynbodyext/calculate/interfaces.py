"""The seams between the calculator layers.

Import direction in ``calculate`` is a rule, not a habit: a module may only
import from the layers *below* it, so each layer can be imported, tested or replaced
without the ones above it.  The order, lowest first — the same tuple
``tests/test_layering_contract.py`` checks every run-time import against:

``interfaces`` · ``display`` · ``params`` · ``diagnostics`` · ``result`` · ``store`` ·
``runtime`` · ``nodes`` · ``bins`` · ``sample``

Two things break that order on their own, and both are handled here rather than by
an import:

- A lower layer needs to *recognise* an object the upper layer defines (is this a
  calculator node?) — that is a :class:`Protocol`, checked structurally.
- A lower layer needs the upper layer to *build* or *serialize* something (rebuild a
  calculator from a payload; wrap transforms in a chain) — that is a registration
  hook, filled in by the layer that owns the classes.

It also holds the **signature type names**: the stable name a calculator class is
identified by in a signature payload (see :func:`signature_type_name`), registered
by ``CalculatorBase.__init_subclass__`` and resolved back to the class by every
layer that reads payloads.

Nothing here imports a sibling module, which is the property that makes it usable
from every layer.  ``tests/test_layering_contract.py`` holds the rule.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pynbodyext import _assembly
from pynbodyext.util._module_aliases import same_declaration
from pynbodyext.util._type import class_path, import_object

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = [
    "CalculatorNode",
    "ScopeLike",
    "is_calculator_node",
    "register_calculator_layer",
    "encode_calculator_payload",
    "decode_calculator_payload",
    "register_node_factory",
    "make_node",
    "signature_type_name",
    "signature_type_version",
    "register_signature_type",
    "resolve_signature_type",
    "SESSION_TAG",
    "STABLE_TAG",
    "is_stable_sim_identity",
]


@runtime_checkable
class CalculatorNode(Protocol):
    """Structural contract for identifying a calculator during dependency traversal.

    The parameter machinery asks "is this value a calculator I should resolve, or a
    dependency I should walk?" without importing the node classes; the node layer
    satisfies this by being a ``CalculatorBase``, and nothing else does.

    Three members, because a runtime protocol check is a ``hasattr`` walk: an object
    that happens to answer ``signature()`` alone (a stored record, a snapshot) must
    not be mistaken for a calculator.

    Examples
    --------
    Check the structural interface of a particle measurement before walking its
    dependencies.

    >>> from pynbodyext.calculate.interfaces import CalculatorNode
    >>> from pynbodyext.properties import ParamSum
    >>> node = ParamSum("mass")
    >>> assert isinstance(node, CalculatorNode)
    >>> assert node.children() == []
    >>> assert not isinstance(node.signature(), CalculatorNode)
    """

    kind: Any

    def signature(self) -> tuple[Any, ...]:
        """Return the calculator's structural identity as a tuple."""
        ...

    def children(self) -> list[Any]:
        """Return the immediate child nodes for dependency traversal."""
        ...


@runtime_checkable
class ScopeLike(Protocol):
    """Scope protocol exposing whether any local operations are configured.

    Notes
    -----
    The `is_empty` property tells the runtime whether a scope contributes
    any operations. Implement it on adapters that participate in scoping.

    Examples
    --------
    Inspect a new measurement before adding any local selection or transform.

    >>> from pynbodyext.calculate.interfaces import ScopeLike
    >>> from pynbodyext.properties import ParamSum
    >>> scope = ParamSum("mass").scope
    >>> assert isinstance(scope, ScopeLike)
    >>> assert scope.is_empty
    """

    @property
    def is_empty(self) -> bool:
        """Report whether the scope contributes no local operations."""
        ...


# ---------------------------------------------------------------------------
# Hooks the node layer installs
# ---------------------------------------------------------------------------

_CALCULATOR_LAYER: dict[str, Callable[..., Any]] = {}
_CALCULATOR_OVERRIDES: dict[str, Callable[..., Any]] = {}
_NODE_FACTORIES: dict[str, Callable[..., Any]] = {}
_FACTORY_OVERRIDES: dict[str, Callable[..., Any]] = {}


def _register_builtin_calculator_base(base: type) -> None:
    """Recognize nodes without loading their readers or writers."""
    _CALCULATOR_LAYER["is_node"] = lambda value: isinstance(value, base)


def _register_builtin_calculator_layer(
    *,
    encode: Callable[..., tuple[Any, bool, tuple[str, ...], tuple[str, ...]]],
    decode: Callable[[dict[str, Any]], Any],
) -> None:
    """Record the shipped callbacks separately from explicit replacements."""
    _CALCULATOR_LAYER.update(encode=encode, decode=decode)


def register_calculator_layer(
    *,
    is_node: Callable[[Any], bool],
    encode: Callable[..., tuple[Any, bool, tuple[str, ...], tuple[str, ...]]],
    decode: Callable[[dict[str, Any]], Any],
) -> None:
    """Install the process-wide calculator detection and serialization callbacks.

    ``is_node`` recognises a calculator object, ``encode`` turns one into a
    ``(payload, constructible, non_constructible_paths, unstable_paths)`` tuple,
    and ``decode`` rebuilds one from a payload. Explicit registrations take
    precedence even if a later import activates the shipped codecs.

    Parameters
    ----------
    is_node : callable
        Predicate identifying a calculator object.
    encode : callable
        Produce the payload and its reconstruction and stability diagnostics.
    decode : callable
        Rebuild the calculator from a trusted payload mapping.

    Returns
    -------
    None
        Installs or replaces all three process-wide callbacks.

    Examples
    --------
    Verify the installed callbacks without replacing them. Application code
    normally consumes the hooks installed during import.

    >>> from pynbodyext.calculate.interfaces import register_calculator_layer
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.interfaces import is_calculator_node
    >>> from pynbodyext.calculate.interfaces import encode_calculator_payload, decode_calculator_payload
    >>> plan = ParamSum("mass")
    >>> assert is_calculator_node(plan)
    >>> payload, ready, _, _ = encode_calculator_payload(plan)
    >>> assert ready and decode_calculator_payload(payload).signature_key == plan.signature_key
    """
    _assembly.require_explicit_registration("calculator layer overrides")
    _CALCULATOR_OVERRIDES.update(is_node=is_node, encode=encode, decode=decode)


def _calculator_hook(kind: str) -> Callable[..., Any]:
    """Do not invoke a shipped hook until its module has finished loading."""
    if kind in _CALCULATOR_OVERRIDES:
        return _CALCULATOR_OVERRIDES[kind]
    _assembly.ensure_calculator_layer()
    return _CALCULATOR_LAYER[kind]


def is_calculator_node(value: Any) -> bool:
    """Whether *value* is a calculator node, per the installed hook.

    Returns
    -------
    bool
        True when the registered calculator layer recognizes the value.
        Returns False when the layer has not been registered.

    Notes
    -----
    The node layer installs the recognition hook. An early check before registration
    returns False even if an object exposes calculator-like methods. Import the
    calculation layer before using this predicate to classify dependencies.

    Examples
    --------
    >>> from pynbodyext.calculate.interfaces import is_calculator_node
    >>> from pynbodyext.properties import ParamSum
    >>> assert is_calculator_node(ParamSum("mass")) and not is_calculator_node("mass")
    """
    recognize = _CALCULATOR_OVERRIDES.get("is_node", _CALCULATOR_LAYER.get("is_node"))
    return bool(recognize(value)) if recognize is not None else False


def encode_calculator_payload(
    calculator: Any, *, path: str = "calculator", inline_array_bytes: int = 128
) -> tuple[Any, bool, tuple[str, ...], tuple[str, ...]]:
    """Encode *calculator* into its signature payload, via the node layer.

    Returns ``(payload, constructible, non_constructible_paths, unstable_paths)``;
    see :class:`~pynbodyext.calculate.result.signature.CalculatorSignature`.

    Parameters
    ----------
    calculator : calculator
        Root of the graph to serialize.
    path : str, default "calculator"
        Root label for diagnostic paths.
    inline_array_bytes : int, default 128
        Maximum array size in bytes to embed in the payload.

    Returns
    -------
    tuple
        Payload, reconstruction flag, non-constructible paths and unstable paths.
        A missing registered encoder raises RuntimeError.

    Examples
    --------
    Inspect replayability and stability separately. A signature can identify an
    array by content even when the payload omits its values.

    >>> from pynbodyext.calculate.interfaces import encode_calculator_payload
    >>> from pynbodyext.properties import ParamSum
    >>> payload, ready, missing, unstable = encode_calculator_payload(ParamSum("mass"))
    >>> assert ready and not missing and not unstable
    >>> assert payload["init"]["parameter"] == "mass"
    """
    encode = _calculator_hook("encode")
    return encode(calculator, path=path, inline_array_bytes=inline_array_bytes)


def decode_calculator_payload(payload: Mapping[str, Any]) -> Any:
    """Rebuild a calculator from *payload*, via the node layer.

    Parameters
    ----------
    payload : mapping
        Trusted serialized calculator graph from the matching encoder.

    Returns
    -------
    object
        Reconstructed calculator supplied by the registered layer.

    See Also
    --------
    encode_calculator_payload : Inspect reconstructibility before decoding.

    Notes
    -----
    The node layer must have registered its decoder. The decoder receives a shallow
    dictionary copy, so nested objects can still be shared. Only reconstruct trusted
    recipes from a compatible environment.

    Examples
    --------
    Check the reconstruction flag on a trusted local payload. Decoding can import
    classes and run their Python constructors.

    >>> from pynbodyext.calculate.interfaces import decode_calculator_payload
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.interfaces import encode_calculator_payload
    >>> plan = ParamSum("mass")
    >>> payload, ready, _, _ = encode_calculator_payload(plan)
    >>> assert ready
    >>> restored = decode_calculator_payload(payload)
    >>> assert restored.signature_key == plan.signature_key
    """
    decode = _calculator_hook("decode")
    return decode(dict(payload))


def _register_builtin_factory(kind: str, factory: Callable[..., Any]) -> None:
    """Store defaults only for keys in the trusted owner table."""
    if _assembly.factory_owner(kind) is None:
        raise ValueError(f"Missing built-in factory owner for {kind!r}")
    _NODE_FACTORIES[kind] = factory


def register_node_factory(kind: str, factory: Callable[..., Any]) -> None:
    """Register a node-building factory under *kind*, for a lower layer to call.

    ``runtime.scopes`` builds a transform chain and a pipeline — both node classes —
    so it asks for them by name instead of importing the node layer.

    Parameters
    ----------
    kind : str
        Registry slot used by make_node.
    factory : callable
        Receives the arguments forwarded by make_node.

    Returns
    -------
    None
        Replaces any existing factory under the same name in this process.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. The pipeline module
    already installs its factory. Exercise that registration through its consumer
    without replacing the process-wide entry.

    >>> from pynbodyext.calculate.interfaces import register_node_factory
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.interfaces import make_node
    >>> from pynbodyext.calculate import Pipeline
    >>> graph = make_node("pipeline", {"stars": ParamSum("mass")})
    >>> assert isinstance(graph, Pipeline)
    >>> assert float(graph(sim)["stars"]) == 4
    """
    # An explicit replacement must survive a later import of a sibling
    # constructor in the shipped module. Keep it separate from those defaults.
    _assembly.require_explicit_registration("node factory overrides")
    _FACTORY_OVERRIDES[kind] = factory


def make_node(kind: str, *args: Any, **kwargs: Any) -> Any:
    """Build the node registered under *kind*.

    The first parameter is positional-only in spirit (it names the registry slot), so
    it is spelled ``kind`` to leave ``name`` free for the node being built.

    Parameters
    ----------
    kind : str
        Name of an installed factory.
    *args : object
        Positional arguments passed to that factory.
    **kwargs : object
        Keyword arguments passed to the same factory.

    Returns
    -------
    object
        Whatever the selected factory constructs. An unknown kind raises RuntimeError.

    Examples
    --------
    Use a two-star snapshot sim with masses 1 and 3 Msol. Use the pipeline
    factory installed by the calculator layer.

    >>> from pynbodyext.calculate.interfaces import make_node
    >>> from pynbodyext.properties import ParamSum
    >>> plan = make_node("pipeline", {"total": ParamSum("mass")})
    >>> assert float(plan(sim)["total"].in_units("Msol")) == 4
    """
    factory = _FACTORY_OVERRIDES.get(kind)
    if factory is None:
        # Registration happens inside the owner's module body. Its import
        # may still have failed, leaving a callback from an incomplete module.
        _assembly.ensure_factory(kind)
        factory = _NODE_FACTORIES.get(kind)
    if factory is None:
        raise RuntimeError(f"no node factory registered as {kind!r}")
    return factory(*args, **kwargs)


# ---------------------------------------------------------------------------
# Signature type names
# ---------------------------------------------------------------------------

#: Declared signature names -> the class they identify.
_SIGNATURE_TYPES: dict[str, type] = {}


def _own(cls: type, attribute: str, default: Any) -> Any:
    """Return *attribute* as declared on *cls* itself, ignoring its bases.

    Type identity is not inherited: a subclass of ``Sphere`` is a different
    calculator and must not be stored, or rebuilt, as a ``Sphere``.
    """
    return cls.__dict__.get(attribute, default)


def signature_type_name(obj: Any) -> str:
    """The name a calculator class (or instance) has in signature payloads.

    The class's own ``signature_name`` when it declares one — conventionally its
    public import path, such as ``"pynbodyext.filters.Sphere"``, which stays put
    when the defining module is reorganised — and otherwise its full
    :func:`~pynbodyext.util._type.class_path`.

    Parameters
    ----------
    obj : type or object
        Calculator class or instance to identify.

    Returns
    -------
    str
        Declared signature name or class path. A subclass needs its own name.

    Examples
    --------
    Different constructor arguments share a type name. Compare complete
    calculator signatures to distinguish configurations.

    >>> from pynbodyext.calculate.interfaces import signature_type_name
    >>> from pynbodyext.properties import ParamSum
    >>> a, b = ParamSum("mass"), ParamSum("temp")
    >>> assert signature_type_name(a) == signature_type_name(b) == signature_type_name(ParamSum)
    >>> assert a.signature_key != b.signature_key
    """
    cls = obj if isinstance(obj, type) else type(obj)
    declared = _own(cls, "signature_name", None)
    return declared if isinstance(declared, str) and declared else class_path(cls)


def signature_type_version(obj: Any) -> int:
    """The class's own ``signature_version`` (0 when it declares none).

    Bump it when what a calculator computes changes for the same parameters, so
    results stored under the old signature stop matching the new code.

    Parameters
    ----------
    obj : type or object
        Class or instance whose revision should be checked.

    Returns
    -------
    int
        Nonnegative revision declared directly on the class, default zero.

    Examples
    --------
    Inspect the revision declared by the class. Changing an instance parameter
    changes its recipe independently of that revision.

    >>> from pynbodyext.calculate.interfaces import signature_type_version
    >>> from pynbodyext.properties import ParamSum
    >>> revision = signature_type_version(ParamSum)
    >>> assert isinstance(revision, int) and revision >= 0
    >>> assert signature_type_version(ParamSum("mass")) == revision
    """
    cls = obj if isinstance(obj, type) else type(obj)
    version = _own(cls, "signature_version", 0)
    if not isinstance(version, int) or isinstance(version, bool) or version < 0:
        raise TypeError(f"{cls.__qualname__}.signature_version must be a non-negative int, got {version!r}")
    return version


def register_signature_type(cls: type) -> None:
    """Register a calculator's own unique signature name.

    CalculatorBase invokes this hook during class creation. Classes without
    a declared name use their definition path. Reloading a class or creating
    a slotted dataclass copy can replace its registration at the same path.

    Parameters
    ----------
    cls : type
        Class defining its own signature name and optional version.

    Returns
    -------
    None
        Registers declared names for later payload resolution in this process.

    Examples
    --------
    Observe the registration performed when the calculator class was defined. Use
    the registry-only lookup to avoid fallback imports.

    >>> from pynbodyext.calculate.interfaces import register_signature_type
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.interfaces import registered_signature_type, signature_type_name
    >>> key = signature_type_name(ParamSum)
    >>> assert registered_signature_type(key) is ParamSum
    """
    signature_type_version(cls)
    name = _own(cls, "signature_name", None)
    if name is None:
        return
    if not isinstance(name, str) or not name:
        raise TypeError(f"{cls.__qualname__}.signature_name must be a non-empty string, got {name!r}")

    # Enforce the same ownership in cold and initialized processes.
    from pynbodyext._routes import SIGNATURES

    declared_by = SIGNATURES.get(name)
    if declared_by and declared_by != (cls.__module__, cls.__qualname__):
        raise TypeError(
            f"signature name {name!r} is already taken by {'.'.join(declared_by)}; {class_path(cls)} cannot claim it"
        )
    # A provider's own types must not escape a failed discovery. Independently
    # imported calculator classes belong to their original module.
    registry = (
        _assembly.declarations(_SIGNATURE_TYPES)
        if _assembly.current_provider() == cls.__module__ else _SIGNATURE_TYPES
    )
    current = registry.get(name)
    if current is not None and current is not cls and not same_declaration(current, cls):
        raise TypeError(
            f"signature name {name!r} is already taken by {class_path(current)}; {class_path(cls)} cannot claim it"
        )
    registry[name] = cls


def registered_signature_type(name: str) -> type | None:
    """Look up an explicitly registered type without importing any code."""
    return _SIGNATURE_TYPES.get(name)


def resolve_signature_type(name: str) -> Any:
    """Resolve a registered calculator name or a trusted import path.

    Parameters
    ----------
    name : str
        Registered signature name or trusted import path.

    Returns
    -------
    object
        Matching registered class, falling back to import resolution.

    Notes
    -----
    Import resolution may execute module initialization. Use only trusted
    paths. Use `registered_signature_type` for a registry-only lookup.

    Examples
    --------
    Resolve a trusted name emitted by a local measurement.

    >>> from pynbodyext.calculate.interfaces import resolve_signature_type
    >>> from pynbodyext.properties import ParamSum
    >>> from pynbodyext.calculate.interfaces import signature_type_name
    >>> key = signature_type_name(ParamSum("mass"))
    >>> assert resolve_signature_type(key) is ParamSum
    """
    _assembly.prepare_type(name)
    registered = registered_signature_type(name)
    if registered is not None:
        return registered
    return import_object(name)


# ---------------------------------------------------------------------------
# Simulation identity tags
# ---------------------------------------------------------------------------

#: First element of a simulation identity that is valid in this process only.
SESSION_TAG = "session"
#: First element of a simulation identity that addresses the same data in every session.
STABLE_TAG = "sim"


def is_stable_sim_identity(identity: tuple[Any, ...]) -> bool:
    """Whether a simulation identity addresses the same data in another session.

    The convention is shared by the runtime (which makes identities, see
    ``runtime.sim_identity``) and the store (which refuses session-only ones for
    persistence), so it lives here, below both.

    Parameters
    ----------
    identity : tuple
        Simulation key following the runtime identity convention.

    Returns
    -------
    bool
        True for a nonempty identity whose first item is not the session tag.

    Examples
    --------
    Check the identity convention before considering persistence. The check
    rejects empty and session-tagged tuples. It does not inspect files or verify
    their contents.

    >>> from pynbodyext.calculate.interfaces import is_stable_sim_identity
    >>> from pynbodyext.calculate.interfaces import SESSION_TAG, STABLE_TAG
    >>> assert not is_stable_sim_identity((SESSION_TAG, 7))
    >>> assert is_stable_sim_identity((STABLE_TAG, "example-snapshot", 7))
    >>> assert not is_stable_sim_identity(())
    """
    return bool(identity) and identity[0] != SESSION_TAG


# Persistence is an optional upper-layer capability. These definitions must stay
# free of runtime/store/ORM imports so Results can delegate saving down this seam.


class DatabaseSession(Protocol):
    def run_calculator(self, calculator: Any, source: Any, *, options: Any, mode: str) -> Any:
        """Run the calculator against the supplied source using the requested database mode and options."""
        ...

    def save_result(self, result: Any, *, name: str | None = None) -> Any:
        """Persist an existing calculation result under an optional name in this session."""
        ...


@dataclass(frozen=True)
class SavedInput:
    """Input facts captured before execution, with no live particle references."""

    signature: tuple[Any, ...]
    root_signature: tuple[Any, ...]
    location: str | None
    root_count: int
    indices: tuple[int, ...] | None = None
    unit_basis: tuple[str, ...] = ()


DATABASE_CONTEXT: ContextVar[tuple[DatabaseSession, str] | None] = ContextVar("pynbodyext_database", default=None)
