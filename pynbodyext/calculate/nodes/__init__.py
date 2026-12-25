"""Calculator node authoring primitives and role-specific node classes."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import NODES as _NODES
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from .base import CalculatorBase, CombinedCalculator
    from .expr import ConstantProperty, LambdaProperty, OpProperty
    from .filters import AndFilter, FilterBase, NotFilter, OrFilter
    from .pipeline import Pipeline
    from .postprocessors import PostprocessorBase
    from .properties import PropertyBase
    from .runtime_base import RuntimeCalculatorBase
    from .transforms import TransformBase, TransformChain, TransformPlan, TransformStep, chain_transforms


def __getattr__(name: str) -> Any:
    """Load the requested node class independently of the recipe codecs."""
    return _lazy_export(globals(), _NODES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _NODES.keys())


__all__ = [
    "CalculatorBase",
    "RuntimeCalculatorBase",
    "CombinedCalculator",
    "PropertyBase",
    "PostprocessorBase",
    "FilterBase",
    "TransformBase",
    "Pipeline",
    "ConstantProperty",
    "LambdaProperty",
    "OpProperty",
    "AndFilter",
    "OrFilter",
    "NotFilter",
    "TransformChain",
    "TransformPlan",
    "TransformStep",
    "chain_transforms",
]
