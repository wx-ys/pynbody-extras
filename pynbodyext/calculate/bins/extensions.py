"""Bin query factories, versioned recipes and the shared extension catalogue."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar

import numpy as np

from .registries import DEFAULT_REGISTRY, BinDerivedSpec, DerivedRegistry
from .statistics import PIPELINE_PARSER, get_statistic, parse_pipeline_key, register_pipeline_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Concatenate

    from .arrays import BinsArray
    from .result import BinNDResult

_T = TypeVar("_T")
_P = ParamSpec("_P")
_TAG = "bin-query/v1"


def same_key(first: Any, second: Any) -> bool:
    """Match recipe tuples like the signature encoder, keeping booleans distinct."""
    if first is second:
        return True
    if isinstance(first, tuple) and isinstance(second, tuple):
        return len(first) == len(second) and all(same_key(a, b) for a, b in zip(first, second, strict=True))
    if isinstance(first, bool) or isinstance(second, bool):
        return False
    return first == second


@dataclass(frozen=True)
class BinQuery(Generic[_T]):
    """One immutable field request, independent of a grid or particle selection."""

    name: str
    version: int
    params: tuple[tuple[str, Any], ...] = ()

    def __hash__(self) -> int:
        return hash((self.name, self.version, self.params))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BinQuery):
            return NotImplemented
        return self.name == other.name and same_key(self.version, other.version) and same_key(self.params, other.params)


def _parameter(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, tuple):
        return tuple(_parameter(v) for v in value)
    if value is None or type(value) in (str, int, bool) or (type(value) is float and math.isfinite(value)):
        return value
    raise TypeError(f"Bin query parameters must be finite scalars, strings or immutable tuples, got {value!r}.")


def _label_parameter(value: Any) -> Any:
    """Mirror recipe numeric identity in field names, preserving tuples and booleans."""
    if isinstance(value, tuple):
        return tuple(_label_parameter(x) for x in value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _request(spec: BinDerivedSpec, params: dict[str, Any]) -> BinQuery[BinsArray]:
    assert spec.signature is not None
    supplied = spec.signature.bind(**params)
    supplied.apply_defaults()
    overrides = []
    for key, arg in supplied.arguments.items():
        value = _parameter(arg)
        default = spec.signature.parameters[key].default
        if not same_key(value, _parameter(default)):
            overrides.append((key, value))
    return BinQuery(spec.name, spec.version, tuple(overrides))


def derived(
    name: str | None = None,
    *,
    version: int,
    ndim: int | None = None,
    axis: str | tuple[str, ...] | None = None,
    coordinates: Sequence[Sequence[str]] = (),
    requires: tuple[str, ...] = (),
    particles: tuple[str, ...] = (),
    condition: Callable[[Any], bool] | None = None,
    allow_sph: bool = False,
    raw: bool = False,
    hidden: bool = False,
) -> Callable[[Callable[Concatenate[Any, _P], Any]], Callable[_P, BinQuery[BinsArray]]]:
    """Register one grid field and return its keyword-only query factory.

    A callback receives the grid with its declared dependencies. Its default
    settings are available as a string key. A radial axis tests the *field*,
    never its display alias. Raw scientific kernels can request the live result.
    """
    if type(version) is not int or version < 1:
        raise ValueError("Derived version must be a positive integer.")
    if ndim is not None and (type(ndim) is not int or ndim < 1):
        raise ValueError("ndim must be a positive integer.")
    if allow_sph and (raw or particles):
        raise ValueError("An SPH derived field may only read other grid fields.")
    axes = (axis,) if isinstance(axis, str) else tuple(axis or ())
    if axes and ndim not in (None, 1):
        raise ValueError("axis specifies allowed fields for a one-dimensional query.")
    if isinstance(coordinates, str) or any(
        isinstance(group, str)
        or not group
        or not all(isinstance(k, str) and k for k in group)
        or (ndim is not None and len(group) != ndim)
        for group in coordinates
    ):
        raise ValueError("coordinates must specify tuples of physical axis names of the declared dimension.")
    if axes and coordinates:
        raise ValueError("Choose axis or coordinates.")
    if any(isinstance(fields, str) for fields in (requires, particles)):
        raise TypeError("Specify requires and particles as tuples of field names.")

    def register(fn: Callable[Concatenate[Any, _P], Any]) -> Callable[_P, BinQuery[BinsArray]]:
        field = name or fn.__name__
        if not field.isidentifier() or field == "density":
            raise ValueError(f"Invalid or reserved bin field {field!r}.")
        signature = inspect.signature(fn)
        args = tuple(signature.parameters.values())
        if not args or args[0].kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            raise TypeError("A derived field must accept a grid.")
        for p in args[1:]:
            if p.kind != p.KEYWORD_ONLY or p.default is p.empty:
                raise TypeError("Derived settings must be keyword-only with defaults.")
            _parameter(p.default)
        settings = signature.replace(parameters=args[1:], return_annotation=BinQuery)
        DEFAULT_REGISTRY.register_derived(
            fn,
            name=field,
            version=version,
            signature=settings,
            ndim=ndim,
            axes=axes,
            coordinates=tuple(tuple(group) for group in coordinates),
            requires=tuple(requires),
            particles=tuple(particles),
            condition=condition,
            allow_sph=allow_sph,
            raw=raw,
            hidden=hidden,
        )
        definition = DEFAULT_REGISTRY.definition(field)
        assert definition is not None

        @wraps(fn)
        def factory(*args: _P.args, **kwargs: _P.kwargs) -> BinQuery[BinsArray]:
            return _request(definition, dict(settings.bind(*args, **kwargs).arguments))

        vars(factory).update(__signature__=settings, __bin_factory__=field)
        return factory

    return register


def query_name(key: Any) -> str:
    """The user-facing name of a single field, including non-default settings."""
    if isinstance(key, tuple) and key and key[0] == _TAG:
        key = decode_key(key)
    if not isinstance(key, BinQuery):
        return str(key)
    if not key.params:
        return key.name
    settings = ", ".join(f"{k}={_label_parameter(v)!r}" for k, v in key.params)
    return f"{key.name}({settings})"


def _definition(key: str | BinQuery[Any]) -> BinDerivedSpec | None:
    if isinstance(key, str):
        return DEFAULT_REGISTRY.definition(key)
    spec = DEFAULT_REGISTRY.definition(key.name)
    if spec is None or type(key.version) is not int or spec.version != key.version or spec.signature is None:
        raise ValueError(f"Bin query {key.name!r} version {key.version} is not registered.")
    if _request(spec, dict(key.params)) != key:
        raise ValueError(f"Invalid settings for bin query {key.name!r}.")
    return spec


def density_base(key: str) -> str | None:
    """Resolve the same density shorthand for recipe binding and live execution."""
    # The entire suffix after @ names one weight column, even when it
    # ends in .density. A density postprocessor belongs to the left side.
    if "@" in key:
        return None
    if key == "density":
        return "mass"
    if key.endswith(".density"):
        base = key.removesuffix(".density")
        if base and not base.endswith("."):
            return base
    return None


def density_numerator(base: str) -> str:
    if base in ("count", "count.sum"):
        return "count"
    return base if base.endswith(".sum") else f"{base}.sum"


def encode_key(key: Any, path: tuple[str, ...] = ()) -> Any:
    """Bind a query and its dependency versions before signing or executing it.

    Unmodified built-ins keep their original string keys. Unknown strings are
    left for the regular query error. Unversioned plugins contribute an opaque
    token which the existing signature encoder marks session-only.
    """
    if isinstance(key, tuple) and key and key[0] == _TAG:
        decode_key(key)
        return key
    if getattr(key, "__bin_factory__", None):
        raise TypeError(f"Call {key.__bin_factory__}() to construct a bin query.")
    if not isinstance(key, (str, BinQuery)):
        return key
    if isinstance(key, str) and (base := density_base(key)) is not None:
        required = (density_numerator(base), "measure")
        deps = tuple(encode_key(dep, path) for dep in required)
        return key if deps == required else (_TAG, key, 0, (), deps)
    spec = _definition(key)
    if spec is not None:
        if spec.name in path:
            raise ValueError("Bin dependency cycle: " + " -> ".join((*path, spec.name)))
        deps = tuple(encode_key(dep, (*path, spec.name)) for dep in spec.requires)
        params = key.params if isinstance(key, BinQuery) else ()
        return key if spec.version == 0 and deps == spec.requires else (_TAG, spec.name, spec.version, params, deps)
    if isinstance(key, str) and (parsed := parse_pipeline_key(key)) is not None:
        _, transforms, stat, _ = parsed
        versions = tuple(PIPELINE_PARSER.versions.get(t, 0) for t in transforms)
        if stat.version != 0 or any(versions):
            return (_TAG, key, stat.version, (), versions)
    return key


def decode_key(key: Any) -> Any:
    """Check that a bound recipe still has the exact registered definitions."""
    if not (isinstance(key, tuple) and key and key[0] == _TAG):
        if isinstance(key, str) and encode_key(key) != key:
            raise ValueError(f"Missing or changed version for bin query {key!r}.")
        return key
    if len(key) != 5 or not isinstance(key[1], str):
        raise ValueError("Malformed bin query recipe.")
    _, name, version, params, _ = key
    value = BinQuery(name, version, params) if params else name
    if not same_key(encode_key(value), key):
        raise ValueError(f"Registered version or dependencies changed for bin query {name!r}.")
    return value


def describe(key: Any, owner: Any = None) -> dict[str, Any]:
    """Describe a registered field without reading or deriving particles."""
    if isinstance(key, tuple):
        key = decode_key(key)
    base = density_base(key) if isinstance(key, str) else None
    if base is not None:
        numerator = density_numerator(base)
        if numerator != "count" and parse_pipeline_key(numerator) is None:
            raise KeyError(f"Unknown bin query {key!r}.")
    spec = _definition("density" if base is not None else key)
    if spec is None:
        parsed = parse_pipeline_key(key)
        if parsed is None:
            raise KeyError(f"Unknown bin query {key!r}.")
        field, transforms, stat, weight = parsed
        stat.validate_weight(weight is not None)
        return {
            "name": key,
            "field": field,
            "transforms": transforms,
            "statistic": PIPELINE_PARSER.canonical_stat(stat),
            **PIPELINE_PARSER.percentile_info(stat),
            "weight": weight,
            "version": stat.version if isinstance(stat.version, int) else None,
            "available": True,
        }
    return {
        "name": query_name(key),
        "version": spec.version if isinstance(spec.version, int) else None,
        "ndim": spec.ndim,
        "axis": spec.axes,
        "coordinates": spec.coordinates,
        "requires": spec.requires if base is None else (density_numerator(base), "measure"),
        "particles": spec.particles,
        "defaults": {p.name: p.default for p in spec.signature.parameters.values()} if spec.signature else {},
        "available": owner is None or spec.is_available(owner),
        "allow_sph": spec.allow_sph,
    }


class BinExtensionRegistry:
    """Thin adapter over the same catalogue used by decorators and replay."""

    def __init__(self, registry: DerivedRegistry | None = None) -> None:
        self.derived = registry or DerivedRegistry()
        self._derived_specs = self.derived._specs

    def register_transform(
        self, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
    ) -> None:
        register_pipeline_transform(name, func, overwrite=overwrite)

    def register_derived(self, owner_cls: type, fn: Any = None, **kwargs: Any) -> Any:
        return self.derived.register(owner_cls, fn, **kwargs)

    def get_derived_spec(self, owner: BinNDResult, key: Any) -> BinDerivedSpec | None:
        return self.derived.get(owner, key.name if isinstance(key, BinQuery) else key)

    def property_keys(self, owner: BinNDResult) -> list[str]:
        return self.derived.keys(owner)

    def query_scope(self, owner: BinNDResult, key: Any) -> str:
        spec = self.get_derived_spec(owner, key)
        return spec.scope if spec is not None else "particles"

    parse_pipeline_key = staticmethod(parse_pipeline_key)
    get_statistic = staticmethod(get_statistic)


BIN_RESULT_EXTENSIONS = BinExtensionRegistry(DEFAULT_REGISTRY.derived)


def _query_literal(value: Any) -> Any:
    """Read only the primitive tuple language used by bin recipes."""
    if isinstance(value, dict) and value.get("type") == "tuple" and isinstance(value.get("items"), list):
        return tuple(_query_literal(item) for item in value["items"])
    if value is None or type(value) in (int, float, bool, str):
        return value
    raise ValueError("Malformed query in bin recipe.")


def validate_query_init(init: dict[str, Any]) -> None:
    """Preflight both projections and eager queries without constructing nodes."""
    if "key" in init:
        values = [init["key"]]
    elif "active" in init:
        active = init["active"]
        if not isinstance(active, dict) or active.get("type") != "tuple" or not isinstance(active.get("items"), list):
            raise ValueError("Malformed active queries in bin recipe.")
        # Calculator-valued entries are checked separately by the graph walker.
        values = [v for v in active["items"] if not (isinstance(v, dict) and "node" in v)]
    else:
        return

    for value in values:
        encoded = _query_literal(value)
        try:
            key = decode_key(encoded)
            if not isinstance(key, (str, BinQuery)) or not same_key(encode_key(key), encoded):
                raise ValueError(f"Missing or incorrect version for bin query {encoded!r}.")
            if isinstance(key, str) and DEFAULT_REGISTRY.definition(key) is None:
                base = density_base(key)
                value_key = density_numerator(base) if base is not None else key
                if value_key != "count" and parse_pipeline_key(value_key) is None:
                    raise ValueError(f"Unregistered bin query {key!r}. Import its plugin first.")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid bin recipe query {encoded!r}.") from exc
