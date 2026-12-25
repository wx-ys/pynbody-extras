"""Historical imports for columns."""

from pynbodyext.calculate.bins.gas_maps import covering_fraction as covering_fraction
from pynbodyext.extensions.postprocessors.columns import CoveringFraction as CoveringFraction
from pynbodyext.extensions.properties.columns import ColumnDensity as ColumnDensity

__all__ = ["ColumnDensity", "CoveringFraction", "covering_fraction"]
