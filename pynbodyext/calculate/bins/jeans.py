"""Historical imports of jeans measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._jeans import evaluate as evaluate, jeans_scales as jeans_scales, validate as validate

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.jeans import (
        JeansQueries as JeansQueries,
        jeans as jeans,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "jeans", ("JeansQueries", "jeans"))
