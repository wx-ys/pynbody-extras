"""Historical imports for clump catalogue."""

from pynbodyext.extensions._shared.clump_catalogue import (
    _members as _members,
    grid_clump_catalogue as grid_clump_catalogue,
)
from pynbodyext.extensions.postprocessors.clump_catalogue import GridClumpCatalogue as GridClumpCatalogue
from pynbodyext.extensions.properties.clump_catalogue import ClumpCatalogue as ClumpCatalogue

__all__ = ["ClumpCatalogue", "GridClumpCatalogue", "grid_clump_catalogue"]
