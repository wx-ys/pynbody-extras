"""Historical imports of photometry measurements and query constructors."""

from typing import TYPE_CHECKING

from ._groups import query_aliases
from ._measurements._photometry import bands as bands, validate as validate

if TYPE_CHECKING:
    from pynbodyext.extensions.bin_derived.photometry import (
        PhotometryQueries as PhotometryQueries,
        photometry as photometry,
        register as register,
    )

__getattr__, __dir__ = query_aliases(globals(), "photometry", ("PhotometryQueries", "photometry"))
