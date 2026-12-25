"""Historical imports of freefall measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._freefall import evaluate as evaluate, shell_geometry as shell_geometry, validate as validate

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.freefall import (
        FreeFallQueries as FreeFallQueries,
        free_fall as free_fall,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "freefall", ("FreeFallQueries", "free_fall"))
