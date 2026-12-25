"""Historical imports for observables."""

from pynbodyext.calculate.bins._measurements._gas_maps import (
    _C_CGS as _C_CGS,
    _THOMSON_CM2 as _THOMSON_CM2,
    _band_power as _band_power,
)
from pynbodyext.extensions.properties.observables import (
    GasProjection as GasProjection,
    gas_projection_image as gas_projection_image,
)

__all__ = ["GasProjection", "gas_projection_image"]
