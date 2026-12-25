"""Historical imports for lensing."""

from pynbodyext.extensions._shared.lensing import (
    lensing_geometry as lensing_geometry,
    lensing_map as lensing_map,
    lensing_profile as lensing_profile,
)
from pynbodyext.extensions.postprocessors.lensing import LensingMap as LensingMap
from pynbodyext.extensions.properties.lensing import LensingProfile as LensingProfile

__all__ = ["LensingMap", "LensingProfile", "lensing_geometry", "lensing_map", "lensing_profile"]
