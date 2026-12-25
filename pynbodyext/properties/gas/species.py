"""Historical imports for species."""

from pynbodyext.extensions._shared.species import check_gas_input as check_gas_input
from pynbodyext.extensions.postprocessors.species import GasSpeciesField as GasSpeciesField
from pynbodyext.extensions.properties.species import GasSpecies as GasSpecies

__all__ = ["GasSpecies", "GasSpeciesField"]
