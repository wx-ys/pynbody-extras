"""Internal energy budget of an isolated particle selection."""

from pynbodyext.extensions._shared.gravity import (
    _self_potential as _self_potential,
    _specific_potential as _specific_potential,
    _thermal_energy as _thermal_energy,
)
from pynbodyext.extensions.properties.binding import SelfBinding

__all__ = ["SelfBinding"]
