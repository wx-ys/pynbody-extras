"""Historical imports of formation measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._formation import _population as _population, _recent as _recent, measure as measure

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.formation import (
        StarFormationQueries as StarFormationQueries,
        register as register,
        star_formation as star_formation,
    )

__getattr__, __dir__ = query_aliases(globals(), "formation", ("StarFormationQueries", "star_formation"))
