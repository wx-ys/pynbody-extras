"""Reusable value operations bound to a single ordinary postprocessor node."""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

if TYPE_CHECKING:
    from collections.abc import Callable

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
_assembly.bind_posts(_OPERATIONS.__getitem__)


def _operation(operation: str, version: int) -> type[Post[Any, Any]]:
    if not isinstance(operation, str):
        raise ValueError(f"Unknown post operation or version: {operation!r} v{version}.")
    _assembly.ensure_posts(operation.partition(".")[0])
    cls = _OPERATIONS.get(operation)
    if cls is None or type(version) is not int or version != cls.version:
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


def _settings(op: Any) -> dict[str, Any]:
    if not is_dataclass(op):
        if vars(op):
            raise TypeError("Declare Post settings on a frozen dataclass")
        return {}
    if not vars(type(op))["__dataclass_params__"].frozen:
        raise TypeError("Post settings require @dataclass(frozen=True)")
    settings = {f.name: getattr(op, f.name) for f in fields(op) if f.init}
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
    >>> from pynbodyext.calculate.bins.volumes import AsVolume
    >>> assert Post.available()["as_volume"] is AsVolume
    """

    name: ClassVar[str]
    version: ClassVar[int]
    family: ClassVar[str] = "value"
    operation_id: ClassVar[str]

    def __init_subclass__(cls, *, name: str | None = None, version: int = 1, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if getattr(cls.process, "__isabstractmethod__", False):
            return
        # slots=True rebuilds a dataclass with its existing class attributes.
        rebuilding = name is None and "__slots__" in vars(cls) and "operation_id" in vars(cls)
        if rebuilding:
            name, version = cls.name, cls.version
        cls.name = name or cls.__name__
        if not cls.name.isidentifier() or type(version) is not int or version < 1:
            raise ValueError("Post requires an identifier and a positive integer version")
        cls.version = version
        _assembly.check_post(cls.__module__, cls.family)
        cls.operation_id = f"{cls.family}.{cls.name}"
        previous = _OPERATIONS.get(cls.operation_id)
        if previous and not (rebuilding and previous.process is cls.process) and not same_declaration(previous, cls):
            raise ValueError(f"Post operation {cls.operation_id!r} is already registered")
        _OPERATIONS[cls.operation_id] = cls

    @classmethod
    def available(cls) -> dict[str, type[Post[Any, Any]]]:
        """Return the registered concrete subclasses visible to this operation family."""
        operations = cls.qualified()
        if cls is Post:
            return {op.name: op for op in sorted(operations.values(), key=lambda op: _assembly.post_order(op.family))}
        return {op.name: op for op in operations.values()}

    @classmethod
    def qualified(cls) -> dict[str, type[Post[Any, Any]]]:
        """List operations by their complete family and name without collisions.

        Examples
        --------
        >>> from pynbodyext.calculate import Post
        >>> operations = Post.qualified()
        >>> assert operations["image.smooth"] is not operations["volume.smooth"]
        """
        _assembly.ensure_posts(None if cls is Post else cls.family)
        return {key: op for key, op in _OPERATIONS.items() if issubclass(op, cls)}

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
    >>> from pynbodyext.calculate.bins.volumes import AsVolume
    >>> x, y, z = (Bin1D(axis, edges=[0, 1]) for axis in "xyz")
    >>> plan = AsVolume()((x @ y @ z)["mass.sum"])
    >>> assert isinstance(plan, BoundPost) and plan.operation == "value.as_volume"
    """

    signature_name = "pynbodyext.calculate.BoundPost"
    operation: str
    version: int
    _config: dict[str, Any]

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
        record_init_value(self, "_config", self._config)
        self._bound = (self.operation, self.version)
        operation = _operation(self.operation, self.version)(**self.settings)
        if operation._node_type() is not type(self):
            raise ValueError("Incompatible post operation and node type")

    def process(self, value: Any) -> Out:
        """Rebuild the bound operation at its recorded version and apply it to the measured value."""
        name, version = self._bound
        return _operation(name, version)(**self.settings).apply(value)


class PostNamespace:
    """Runtime completion and invocation for explicitly imported operations."""

    def __init__(self, available: Callable[[], dict[str, type[Post[Any, Any]]]], source: Any) -> None:
        self._available = available
        self._source = source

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
