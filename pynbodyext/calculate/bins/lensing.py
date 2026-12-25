"""Historical imports of lensing measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._lensing import (
    _critical as _critical,
    _sheet as _sheet,
    from_annuli as from_annuli,
    measure as measure,
)

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.lensing import (
        LensingQueries as LensingQueries,
        lensing as lensing,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "lensing", ("LensingQueries", "lensing"))
