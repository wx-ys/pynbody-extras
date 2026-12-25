"""Historical imports of halo measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._halo import (
    measure_cgm as measure_cgm,
    measure_equilibrium as measure_equilibrium,
    validate_equilibrium as validate_equilibrium,
)

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.halo import (
        CGMPhaseQueries as CGMPhaseQueries,
        CGMQueries as CGMQueries,
        EquilibriumQueries as EquilibriumQueries,
        cgm as cgm,
        equilibrium as equilibrium,
        register as register,
    )

__getattr__, __dir__ = query_aliases(
    globals(), "halo", ("EquilibriumQueries", "CGMPhaseQueries", "CGMQueries", "equilibrium", "cgm")
)
