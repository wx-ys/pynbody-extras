"""Calculator node authoring primitives and role-specific node classes."""

from typing import TYPE_CHECKING, Any

from pynbodyext._routes import NODES as _NODES
from pynbodyext.util._module_aliases import lazy_export as _lazy_export

if TYPE_CHECKING:
    from .base import CalculatorBase as CalculatorBase, CombinedCalculator as CombinedCalculator
    from .expr import ConstantProperty as ConstantProperty, LambdaProperty as LambdaProperty, OpProperty as OpProperty
    from .filters import AndFilter as AndFilter, FilterBase as FilterBase, NotFilter as NotFilter, OrFilter as OrFilter
    from .pipeline import Pipeline as Pipeline
    from .postprocessors import PostprocessorBase as PostprocessorBase
    from .properties import PropertyBase as PropertyBase
    from .runtime_base import RuntimeCalculatorBase as RuntimeCalculatorBase
    from .transforms import (
        TransformBase as TransformBase,
        TransformChain as TransformChain,
        TransformPlan as TransformPlan,
        TransformStep as TransformStep,
        chain_transforms as chain_transforms,
    )


def __getattr__(name: str) -> Any:
    """Load the requested node class independently of the recipe codecs."""
    return _lazy_export(globals(), _NODES, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | _NODES.keys())


# The trusted lazy routes come from the type imports above.
__all__ = list(_NODES)
