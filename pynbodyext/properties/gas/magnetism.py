"""Historical imports for magnetism."""

from pynbodyext.extensions._shared.magnetism import _GAUSS as _GAUSS, _vector as _vector
from pynbodyext.extensions.properties.magnetism import (
    CosmicRayPressure as CosmicRayPressure,
    DiscMagneticField as DiscMagneticField,
    MagneticDiagnostics as MagneticDiagnostics,
)

__all__ = ["MagneticDiagnostics", "CosmicRayPressure", "DiscMagneticField"]
