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

    from ._column_docs import ColumnGroup
    from ._particle_inputs import ParticleInputs
    from .result import BinNDResult

T = TypeVar("T")


def column_names(result: type[Any], prefix: str = "", **aliases: str) -> dict[str, str]:
    """Derive stored names from query members, keeping the few distinct recipe names explicit."""
    return {f.name: aliases.get(f.name, prefix + f.name.removeprefix(prefix)) for f in fields(result)}


def register_columns(
    names: Mapping[str, str],
    options: type[Any],
    measure: Callable[[ParticleInputs, Any], dict[str, Any]],
    *,
    version: int,
    ndim: int | None = None,
    axis: tuple[str, ...] = (),
    coordinates: tuple[tuple[str, ...], ...] = (),
    condition: Callable[[Any], bool] | None = None,
    particles: tuple[str, ...] = (),
    hidden: tuple[str, ...] = (),
    docs: ColumnGroup | None = None,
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

        if docs is not None:
            docs.document(column)(value)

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
            inputs="grid",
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
