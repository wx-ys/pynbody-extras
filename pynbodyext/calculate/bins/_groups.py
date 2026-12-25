"""Typed column families sharing one particle kernel per grid and configuration."""

from __future__ import annotations

import inspect
from dataclasses import fields
from typing import TYPE_CHECKING, Any, TypeVar

from ._particle_inputs import particle_inputs
from .extensions import _request
from .registries import DEFAULT_REGISTRY

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .result import BinNDResult

T = TypeVar("T")


def query_aliases(
    namespace: dict[str, Any], module: str, names: tuple[str, ...]
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
    """Retain historical imports without loading a provider while importing a kernel."""

    def register() -> None:
        from pynbodyext._assembly import ensure

        ensure("bin_derived")

    def lookup(name: str) -> Any:
        if name == "register":
            return register
        if name not in names:
            raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")
        from pynbodyext._assembly import provider

        return provider("bin_derived", module, name)

    def entries() -> list[str]:
        return sorted(namespace.keys() | set(names) | {"register"})

    return lookup, entries


def register_columns(
    names: Mapping[str, str],
    options: type[Any],
    measure: Callable[[Any, Any], dict[str, Any]],
    *,
    version: int,
    ndim: int | None = None,
    axis: tuple[str, ...] = (),
    coordinates: tuple[tuple[str, ...], ...] = (),
    condition: Callable[[Any], bool] | None = None,
    particles: tuple[str, ...] = (),
    hidden: tuple[str, ...] = (),
) -> None:
    """Give each scalar column its own versioned key and one common options signature.

    The frozen keyword-only options class defines the canonical defaults. Only
    requested columns enter the archive. Numerical results stay local to the grid.
    """
    signature = inspect.signature(options)
    if any(p.kind != p.KEYWORD_ONLY or p.default is p.empty for p in signature.parameters.values()):
        raise TypeError("Column settings require keyword-only defaults")

    def register(column: str, name: str) -> None:
        def value(grid: BinNDResult, **kwargs: Any) -> Any:
            params = options(**kwargs)
            data = grid.queries.group((measure, version, params), lambda: measure(particle_inputs(grid), params))
            if column not in data:
                raise ValueError(f"Column {column!r} requires additional input fields.")
            return data[column]

        DEFAULT_REGISTRY.register_derived(
            value,
            name=name,
            signature=signature,
            version=version,
            ndim=ndim,
            axes=axis,
            coordinates=coordinates,
            condition=condition,
            particles=particles,
            hidden=column in hidden,
            raw=True,
        )

    for column, name in names.items():
        register(column, name)


def requests(result: type[T], names: Mapping[str, str], options: Any) -> T:
    """Bind validated options to each public query, preserving field-specific identity."""
    settings = {field.name: getattr(options, field.name) for field in fields(options)}
    values = {}
    for column, name in names.items():
        spec = DEFAULT_REGISTRY.definition(name)
        if spec is None:
            raise ValueError(f"Unregistered column {name!r}")
        values[column] = _request(spec, settings)
    return result(**values)
