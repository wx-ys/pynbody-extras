"""Read operation documentation from the active bin and image hosts at build time."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._query_forms import QueryForm


def _forms(group: str) -> dict[str, QueryForm]:
    # Load the grammar, axis and density implementations in the build process.
    from pynbodyext.calculate.bins import _query_engines, axes, axis_materializer  # noqa: F401
    from pynbodyext.calculate.bins._query_forms import query_forms

    return query_forms(group)


def operation_topics(group: str, registry: Any) -> dict[str, Any]:
    """Snapshot extension keys or parse syntax examples without evaluating a particle query."""
    from pynbodyext.calculate.bins.extensions import describe

    result: dict[str, Any] = {}
    for key, (_, source) in sorted(_forms(group).items()):
        if isinstance(source, str):
            result[key] = sorted(getattr(registry, source)) if group == "axes" else source
        else:
            result[key] = {token: {k: v for k, v in describe(token).items() if k != "available"} for token in source}
    return result


def operation_doc(group: str, name: str, metadata: object = None) -> tuple[str, Any]:
    """Resolve a registration to its own NumPy docstring and inspectable implementation."""
    from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY as registry

    owner: Any
    if group == "statistics":
        stat = registry.stat.get(name)
        if stat is None:
            raise KeyError(name)
        owner = type(stat)
        definition = getattr(owner, "definition", None)
        if definition is not None:
            owner = definition[0]
    elif group == "transforms":
        owner = registry.pipeline.transform_owner(name)
    elif group == "image_views":
        from pynbodyext.calculate.bins import ImagePost  # noqa: F401
        from pynbodyext.imaging.image import ImageData

        owner = ImageData.views()[name]
    else:
        owner = _forms(group)[name].owner
    return inspect.cleandoc(owner.__doc__ or ""), owner
