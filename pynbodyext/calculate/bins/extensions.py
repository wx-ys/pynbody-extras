"""Bin query factories, versioned recipes and the shared extension catalogue."""

from __future__ import annotations

import inspect
import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any, Generic, ParamSpec, TypeVar

import numpy as np

from ._adapters.query_metadata import QUERY_TAG as _TAG, is_projection
from .registries import DEFAULT_REGISTRY, BinDerivedSpec, DerivedRegistry, density_base as density_base
from .statistics import PIPELINE_PARSER, get_statistic, parse_pipeline_key, register_pipeline_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Concatenate

    from .arrays import BinsArray
    from .result import BinNDResult

_T = TypeVar("_T")
_P = ParamSpec("_P")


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
    """An immutable, versioned request for a derived field on a compatible grid.

    Attributes
    ----------
    name : str
        Registered field name.
    version : int
        Definition version expected by the request.
    params : tuple of pairs
        Named overrides of the factory defaults in declaration order.

    See Also
    --------
    derived : Register a factory and specify its input dependencies.

    Notes
    -----
    Construct a query with the factory returned by derived. The request does not
    retain particles, grid state or measured values. Immutable settings
    distinguish cache entries and recipe identities. Default settings are omitted
    from params.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Register the example field once.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import BinQuery, Bin1D, derived
    >>> @derived(version=1, ndim=1, axis="x", requires=("count",))
    ... def example_populated(grid, *, minimum=1):
    ...     return grid["count"] >= minimum
    >>> request = example_populated(minimum=2)
    >>> grid = Bin1D("x", edges=[0, 1, 2])(sim)
    >>> np.testing.assert_array_equal(grid[request], [True, False])
    >>> assert isinstance(request, BinQuery)
    >>> assert request.params == (("minimum", 2),)
    >>> assert example_populated().params == ()
    """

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


def _named_request(name: str, **params: Any) -> BinQuery[BinsArray]:
    spec = DEFAULT_REGISTRY.definition(name)
    if spec is None:
        raise ValueError(f"Missing bin query definition for {name!r}.")
    return _request(spec, params)


def _request(spec: BinDerivedSpec, params: dict[str, Any]) -> BinQuery[BinsArray]:
    if not spec.parameterized:
        raise ValueError(f"Field {spec.name!r} does not accept a BinQuery.")
    return BinQuery(spec.name, spec.version, _overrides(spec.signature, params))


def _overrides(signature: inspect.Signature, params: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Normalize field settings identically for live queries and detached value adapters."""
    supplied = signature.bind(**params)
    supplied.apply_defaults()
    overrides = []
    for key, arg in supplied.arguments.items():
        value = _parameter(arg)
        default = signature.parameters[key].default
        if not same_key(value, _parameter(default)):
            overrides.append((key, value))
    return tuple(overrides)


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
    method_parameter: str | None = None,
) -> Callable[[Callable[Concatenate[Any, _P], Any]], Callable[_P, BinQuery[BinsArray]]]:
    """Register a grid-aligned field and return its keyword-only query factory.

    Parameters
    ----------
    name : str, optional
        Unique field identifier, defaulting to the decorated function name.
    version : int
        Positive definition version. Increment when the algorithm changes.
    ndim : int, optional
        Required grid dimension.
    axis : str or tuple of str, optional
        Allowed physical field names for one-dimensional data.
    coordinates : sequence of sequences, optional
        Allowed combinations of physical coordinates. Use instead of axis.
    requires : tuple of str, optional
        Upstream grid columns read by the callback.
    particles : tuple of str, optional
        Particle fields required by the callback.
    condition : callable, optional
        Additional predicate evaluated for grid availability.
    allow_sph : bool, default False
        Offer the field on SPH grids. Only grid dependencies are allowed there.
    raw : bool, default False
        Give a scientific kernel the live result instead of the restricted
        dependency view.
    hidden : bool, default False
        Hide the field from ordinary discovery.
    method_parameter : str, optional
        Name of the string setting identifying the measurement method in saved visual products.

    Returns
    -------
    callable
        Decorator replacing a measurement function with a factory. Calling the
        factory returns a BinQuery, evaluated when selected on a grid.

    See Also
    --------
    statistic : Reduce the particle sample of one bin to a scalar.

    Notes
    -----
    The function takes a grid followed by keyword-only settings with immutable
    defaults. Use finite scalar values, strings, None or tuples. Axis tests use
    physical fields, so a display alias cannot change their meaning. Register the
    definition in each execution and replay process.

    Read a default field by its string name or pass an explicit request. The
    callback must return data aligned with the grid.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Register the example field once.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins import derived, Bin1D
    >>> @derived(version=1, ndim=1, axis="x", requires=("count",))
    ... def example_populated(grid, *, minimum=1):
    ...     return grid["count"] >= minimum
    >>> request = example_populated(minimum=2)
    >>> grid = Bin1D("x", edges=[0, 1, 2])(sim)
    >>> np.testing.assert_array_equal(grid[request], [True, False])
    >>> np.testing.assert_array_equal(grid["example_populated"], [True, True])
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
        field = fn.__name__ if name is None else name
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
        if method_parameter is not None and (
            method_parameter not in settings.parameters
            or not isinstance(settings.parameters[method_parameter].default, str)
        ):
            raise ValueError("method_parameter must name a string setting")
        DEFAULT_REGISTRY.register_derived(
            fn,
            name=field,
            version=version,
            signature=settings,
            method_parameter=method_parameter,
            ndim=ndim,
            axes=axes,
            coordinates=tuple(tuple(group) for group in coordinates),
            requires=tuple(requires),
            particles=tuple(particles),
            condition=condition,
            allow_sph=allow_sph,
            inputs="columns" if not raw else "particles" if getattr(fn, "__bin_particle_inputs__", False) else "grid",
            hidden=hidden,
        )
        definition = DEFAULT_REGISTRY.derived.declared(field)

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
    if spec is None or type(key.version) is not int or spec.version != key.version or not spec.parameterized:
        raise ValueError(f"Bin query {key.name!r} version {key.version} is not registered.")
    if _request(spec, dict(key.params)) != key:
        raise ValueError(f"Invalid settings for bin query {key.name!r}.")
    return spec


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
    return _bind_key(key, path, {}) if isinstance(key, (str, BinQuery)) else key


def _bind_key(key: str | BinQuery[Any], path: tuple[str, ...], bound: dict[str, Any]) -> Any:
    """Share completed named dependencies without sharing caller settings."""
    if isinstance(key, str) and key in bound:
        return bound[key]
    required: tuple[str, ...]
    if isinstance(key, str) and (base := density_base(key)) is not None:
        name, version, required = key, 0, (density_numerator(base), "measure")
    elif (spec := _definition(key)) is not None:
        name, version, required = spec.name, spec.version, spec.requires
    else:
        assert isinstance(key, str)
        bound[key] = _stat_recipe(key)
        return bound[key]
    if name in path:
        raise ValueError("Bin dependency cycle: " + " -> ".join((*path, name)))
    deps = tuple(_bind_key(dep, (*path, name), bound) for dep in required)
    params = key.params if isinstance(key, BinQuery) else ()
    recipe = key if version == 0 and deps == required else (_TAG, name, version, params, deps)
    if isinstance(key, str):
        bound[key] = recipe
    return recipe


def _uses_inverse_cdf(key: Any) -> bool:
    """Recognize both literal percentile queries and versioned dependencies."""
    if isinstance(key, tuple) and len(key) == 5 and key[0] == _TAG:
        return _uses_inverse_cdf(key[1]) or any(_uses_inverse_cdf(dep) for dep in key[4])
    parts = PIPELINE_PARSER.split(key) if isinstance(key, str) else None
    return parts is not None and parts[2].lower().startswith("icdf")


def _stat_recipe(key: str) -> Any:
    if parsed := parse_pipeline_key(key):
        _, transforms, stat, _ = parsed
        versions = tuple(PIPELINE_PARSER.versions.get(t, 0) for t in transforms)
        if stat.version != 0 or any(versions):
            return (_TAG, key, stat.version, (), versions)
    return key


@contextmanager
def _resolving(name: str, path: list[str], bound: dict[str, Any]) -> Iterator[None]:
    """Guard callbacks and keep prepared dependencies local to the current request."""
    if name in path:
        raise ValueError("Bin dependency cycle: " + " -> ".join((*path, name)))
    path.append(name)
    try:
        yield
    finally:
        path.pop()
        if not path:
            bound.clear()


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
        "defaults": {p.name: p.default for p in spec.signature.parameters.values()},
        "available": owner is None or spec.is_available(owner),
        "allow_sph": spec.allow_sph,
    }


class BinExtensionRegistry:
    """Thin adapter over the same catalogue used by decorators and replay."""

    def __init__(self, registry: DerivedRegistry | None = None) -> None:
        self.derived = registry or DerivedRegistry()

    def register_transform(
        self, name: str, func: Callable[[np.ndarray], np.ndarray], *, overwrite: bool = False
    ) -> None:
        """Register a named array transform for statistic pipelines with optional replacement."""
        register_pipeline_transform(name, func, overwrite=overwrite)

    def register_derived(self, owner_cls: type, fn: Any = None, **kwargs: Any) -> Any:
        """Register a derived field for a grid class using its derived field registry."""
        return self.derived.register(owner_cls, fn, **kwargs)

    def get_derived_spec(self, owner: BinNDResult, key: Any) -> BinDerivedSpec | None:
        """Look up a derived query definition by name for the given grid."""
        return self.derived.get(owner, key.name if isinstance(key, BinQuery) else key)

    def property_keys(self, owner: BinNDResult) -> list[str]:
        """List the derived field keys registered for this grid."""
        return self.derived.keys(owner)

    def query_scope(self, owner: BinNDResult, key: Any) -> str:
        """Return a derived query's declared scope or default to the current particles."""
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


def query_method(init: dict[str, Any]) -> str | None:
    """Read a declared method from a bound query without activating any providers."""
    key = _query_literal(init.get("key"))
    if not isinstance(key, tuple) or len(key) != 5 or key[0] != _TAG or not isinstance(key[1], str):
        return None
    try:
        spec = DEFAULT_REGISTRY.derived.declared(key[1])
    except KeyError:
        return None
    parameter = spec.method_parameter
    if parameter is None or not same_key(spec.version, key[2]):
        return None
    return str(dict(key[3]).get(parameter, spec.signature.parameters[parameter].default))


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
        if is_projection(encoded):
            continue
        try:
            key = decode_key(encoded)
            if not isinstance(key, (str, BinQuery)):
                raise ValueError(f"Missing or incorrect version for bin query {encoded!r}.")
            if isinstance(key, str) and DEFAULT_REGISTRY.definition(key) is None:
                base = density_base(key)
                value_key = density_numerator(base) if base is not None else key
                if value_key != "count" and parse_pipeline_key(value_key) is None:
                    raise ValueError(f"Unregistered bin query {key!r}. Import its plugin first.")
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid bin recipe query {encoded!r}.") from exc
