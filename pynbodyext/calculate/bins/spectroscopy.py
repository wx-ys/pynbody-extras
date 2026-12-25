"""Historical imports of spectroscopy measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._spectroscopy import inputs as inputs, measure as measure

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.spectroscopy import (
        SpectroscopicQueries as SpectroscopicQueries,
        register as register,
        spectroscopy as spectroscopy,
    )

__getattr__, __dir__ = query_aliases(globals(), "spectroscopy", ("SpectroscopicQueries", "spectroscopy"))
