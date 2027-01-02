"""Reusable value operations bound to a single ordinary postprocessor node."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from copy import deepcopy
from dataclasses import field, fields, is_dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.runtime import CalcRuntime

from pynbody.snapshot import SimSnap

from pynbodyext import _assembly
from pynbodyext.calculate.params.fields import Param, record_init_value  # noqa: F401 - generated source annotation
from pynbodyext.calculate.result.result import Result
from pynbodyext.calculate.store.base import RecordRef
from pynbodyext.util._module_aliases import same_declaration

from .base import CalculatorBase
from .postprocessors import PostprocessorBase

In = TypeVar("In")
Out = TypeVar("Out")
_OPERATIONS: dict[str, type[Post[Any, Any]]] = {}
_HOSTS: dict[str, type[Post[Any, Any]]] = {}


def _lookup(operation: str) -> type[Post[Any, Any]]:
    """Keep existing value.* adapter keys independent of scientific providers."""
    if not _assembly.ensure_adapter(operation):
        _assembly.ensure_posts(operation.partition(".")[0])
    return _OPERATIONS[operation]


_assembly.bind_posts(_lookup)


def _operation(operation: str, version: int) -> type[Post[Any, Any]]:
    if not isinstance(operation, str):
        raise ValueError(f"Unknown post operation or version: {operation!r} v{version}.")
    try:
        cls = _lookup(operation)
    except KeyError:
        raise ValueError(
            f"Unknown post operation or version: {operation!r} v{version}. Import its defining module."
        ) from None
    if type(version) is not int or version != cls.version:
        raise ValueError(f"Unknown post operation or version: {operation!r} v{version}. Import its defining module.")
    return cls


def _require_static(value: Any) -> None:
    if isinstance(value, (CalculatorBase, Result, RecordRef, SimSnap)) or callable(value):
        raise TypeError("Post settings must be static. Bind calculators through source.")
    if isinstance(value, dict):
        for key, item in value.items():
            _require_static(key)
            _require_static(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_static(item)


def _execution_limits(op: Any) -> dict[str, int]:
    """Separate declared resource ceilings after the operation has validated its settings."""
    limits: dict[str, int] = {}
    if is_dataclass(op):
        for setting in fields(op):
            if setting.metadata.get("post_execution_limit"):
                limit = getattr(op, setting.name)
                if type(limit) is not int or limit < 0:
                    raise ValueError("Post execution limits must be nonnegative integers")
                limits[setting.name] = limit
    return limits


def _settings(op: Any) -> dict[str, Any]:
    if not is_dataclass(op):
        if vars(op):
            raise TypeError("Declare Post settings on a frozen dataclass")
        return {}
    if not vars(type(op))["__dataclass_params__"].frozen:
        raise TypeError("Post settings require @dataclass(frozen=True)")
    # An optional scalar execution setting can retain older recipe keys
    # when the operation explicitly declares its default safe to omit.
    settings = {
        f.name: getattr(op, f.name)
        for f in fields(op)
        if f.init and not (f.metadata.get("post_omit_default") and getattr(op, f.name) == f.default)
    }
    _require_static(settings)
    return deepcopy(settings)


class Post(Generic[In, Out], ABC):
    """Transform a public value directly or bind the operation to its source.

    Attributes
    ----------
    name : str
        Registered name for the operation.
    family : str
        Namespace grouping compatible upstream values.
    version : int
        Operation version required for replay.
    operation_id : str
        Qualified operation identity.

    See Also
    --------
    BoundPost : Retain an operation in a calculator graph.

    Notes
    -----
    Implement `process(value)` on a frozen dataclass. Use `op.apply(value)`
    for detached data and `op(calculator)` to resolve the input at run time.

    Examples
    --------
    >>> from pynbodyext.calculate import Post
    >>> from pynbodyext.calculate.bins.volumes import AsVolumePlan
    >>> assert Post.available()["volume_plan"] is AsVolumePlan
    """

    name: ClassVar[str]
    version: ClassVar[int]
    family: ClassVar[str] = "value"
    operation_id: ClassVar[str]

    def __init_subclass__(
        cls, *, name: str | None = None, version: int = 1, _host: bool = False, **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        if _host:
            # A failed import can leave an old declaration behind. Only its
            # own module may install this host again when the import retries.
            previous_host = _HOSTS.get(cls.family)
            if (previous_host and not same_declaration(previous_host, cls)) or not getattr(
                cls.process, "__isabstractmethod__", False
            ):
                raise TypeError(f"Expected one abstract Post host for {cls.family!r}")
            _HOSTS[cls.family] = cls
        if getattr(cls.process, "__isabstractmethod__", False):
            return
        # slots=True rebuilds a dataclass with its existing class attributes.
        rebuilding = name is None and "__slots__" in vars(cls) and "operation_id" in vars(cls)
        if rebuilding:
            name, version = cls.name, cls.version
        cls.name = name or cls.__name__
        if not isinstance(cls.family, str) or not cls.family.isidentifier():
            raise ValueError("Post requires an identifier for its family")
        if not cls.name.isidentifier() or type(version) is not int or version < 1:
            raise ValueError("Post requires an identifier and a positive integer version")
        cls.version = version
        _assembly.check_post(cls.__module__, cls.family)
        cls.operation_id = f"{cls.family}.{cls.name}"
        for family, owner in _HOSTS.copy().items():
            if family != cls.family and issubclass(cls, owner):
                raise TypeError(f"{owner.__name__} operations must use family {family!r}")
        # Install defaults before accepting an external declaration. A duplicate
        # must fail here, without leaving an otherwise usable family poisoned.
        module = cls.__module__ or ""
        if not module.startswith("pynbodyext.calculate."):
            adapter = _assembly.ensure_adapter(cls.operation_id)
            if not adapter and not module.startswith("pynbodyext.extensions."):
                _assembly.ensure_posts(cls.family)
        if cls.family in {"image", "profile", "volume"}:
            host = _HOSTS.get(cls.family)
            if host is None or not issubclass(cls, host):
                raise TypeError(f"{cls.operation_id} must inherit {cls.family.title()}Post")
        operations = _assembly.declarations(_OPERATIONS) if module.startswith("pynbodyext.extensions.") else _OPERATIONS
        previous = operations.get(cls.operation_id)
        if previous and not (rebuilding and previous.process is cls.process) and not same_declaration(previous, cls):
            raise ValueError(f"Post operation {cls.operation_id!r} is already registered")
        operations[cls.operation_id] = cls

    @classmethod
    def available(cls) -> dict[str, type[Post[Any, Any]]]:
        """Use short names within a host and qualify collisions in the full inventory."""
        operations = cls.qualified().values()
        counts = Counter(op.name for op in operations)
        return {op.name if counts[op.name] == 1 else op.operation_id: op for op in operations}

    @classmethod
    def for_family(cls, family: str) -> dict[str, type[Post[Any, Any]]]:
        """List short operation names for one host, preserving other hosts' lazy discovery.

        Examples
        --------
        >>> from pynbodyext.calculate import Post
        >>> Post.for_family("field")["covering_fraction"].operation_id
        'field.covering_fraction'
        """
        if not isinstance(family, str) or not family.isidentifier():
            raise ValueError("Post requires an identifier for its family")
        if family == "value":
            _assembly.ensure_adapter(None)
        _assembly.ensure_posts(family)
        return {op.name: op for op in _OPERATIONS.copy().values() if op.family == family and issubclass(op, cls)}

    @classmethod
    def qualified(cls) -> dict[str, type[Post[Any, Any]]]:
        """List operations by their complete family and name without collisions.

        Examples
        --------
        >>> from pynbodyext.calculate import Post
        >>> operations = Post.qualified()
        >>> assert operations["image.smooth"] is not operations["volume.smooth"]
        """
        if cls is not Post:
            return {op.operation_id: op for op in cls.for_family(cls.family).values()}
        _assembly.ensure_adapter(None)
        _assembly.ensure_posts()
        return _OPERATIONS.copy()

    @abstractmethod
    def process(self, value: In) -> Out:
        """Consume only the upstream public value."""

    def apply(self, value: In) -> Out:
        """Process a measured value directly."""
        if isinstance(value, (CalculatorBase, Result, RecordRef, SimSnap)):
            raise TypeError("Pass the public measured value or bind an upstream calculator with op(calculator)")
        return self.process(value)

    def __call__(self, source: CalculatorBase[Any, In]) -> BoundPost[Out]:
        """Bind this operation to a source calculator for later execution."""
        if not isinstance(source, CalculatorBase):
            raise TypeError("Post requires a Calculator source. Use op.apply(value) for measured data.")
        return self._node_type()(self.operation_id, self.version, _settings(self), source=cast("Any", source))

    def _node_type(self) -> type[BoundPost[Out]]:
        return BoundPost


@PostprocessorBase.dataclass
class BoundPost(PostprocessorBase[Out], Generic[Out]):
    """Apply a versioned, registered operation to a calculator's public value.

    Parameters
    ----------
    operation : str
        Qualified operation name, including the input family.
    version : int
        Implementation revision required to reconstruct this plan.
    _config : dict
        Static operation settings captured when binding the calculator.
    source : calculator
        Upstream calculator, supplied by keyword. Its public result is the
        input to the bound operation.

    Returns
    -------
    object
        The operation's measured output under .run(sim).value. Its type
        depends on the registered operation.

    Attributes
    ----------
    operation : str
        Registered operation identity.
    version : int
        Required implementation version.

    See Also
    --------
    Post : Bind an operation by calling it on a calculator.

    Notes
    -----
    Read the saved arguments through `settings`. Replay resolves the name
    and version from the registry, so register custom operations first.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D, BoundPost
    >>> from pynbodyext.calculate.bins.volumes import AsVolumePlan
    >>> x, y, z = (Bin1D(axis, edges=[0, 1]) for axis in "xyz")
    >>> plan = AsVolumePlan()((x @ y @ z)["mass.sum"])
    >>> assert isinstance(plan, BoundPost) and plan.operation == "value.volume_plan"
    """

    signature_name = "pynbodyext.calculate.BoundPost"
    operation: str
    version: int
    _config: dict[str, Any] = field(metadata={"keyword_settings": True})

    @property
    def settings(self) -> dict[str, Any]:
        """Return a copy so callers cannot change a signed operation in place."""
        return deepcopy(self._config)

    @staticmethod
    def _validate_recipe_init(init: dict[str, Any]) -> None:
        if not isinstance(init.get("operation"), str) or type(init.get("version")) is not int:
            raise ValueError("Post recipe requires an operation and integer version")
        _operation(init["operation"], init["version"])

    def __post_init__(self) -> None:
        _require_static(self._config)
        # Capture an isolated snapshot for both hashing and execution. Public
        # dicts or arrays can otherwise be mutated after the hash was cached.
        self._config = deepcopy(self._config)
        self._bound = (self.operation, self.version)
        operation = _operation(self.operation, self.version)(**self.settings)
        if operation._node_type() is not type(self):
            raise ValueError("Incompatible post operation and node type")
        # An operation may opt in only for limits proven to leave all scientific outputs unchanged.
        self._execution_limits = _execution_limits(operation)
        for key in self._execution_limits:
            self._config.pop(key, None)
        record_init_value(self, "_config", self._config)

    def compute(self, runtime: CalcRuntime, params: Any) -> Out:
        """Record requested limits on the producer only, before executing the bound operation."""
        if self._execution_limits:
            current = getattr(runtime.ctx, "current_node", None)
            if current is not None:
                current.run.artifacts["execution_limits"] = tuple(
                    (self.operation, self.to_signature().hash, name, limit)
                    for name, limit in self._execution_limits.items()
                )
        return super().compute(runtime, params)

    def process(self, value: Any) -> Out:
        """Rebuild the bound operation at its recorded version and apply it to the measured value."""
        name, version = self._bound
        return _operation(name, version)(**self.settings, **self._execution_limits).apply(value)


class PostNamespace:
    """Runtime completion and invocation for explicitly imported operations."""

    def __init__(self, available: Callable[[], dict[str, type[Post[Any, Any]]]], source: Any) -> None:
        self._available = available
        self._source = source

    @classmethod
    def for_field(cls, source: Any) -> PostNamespace:
        """Bind field operations to a measured field or a deferred map job."""
        return cls(lambda: Post.for_family("field"), source)

    def __dir__(self) -> list[str]:
        return sorted(self._available())

    def __getattr__(self, name: str) -> Any:
        cls = self._available().get(name)
        if cls is None:
            raise AttributeError(name)

        def invoke(**settings: Any) -> Any:
            op = cls(**settings)
            if isinstance(self._source, CalculatorBase):
                return op(self._source)
            return op.apply(self._source)

        return invoke
