"""Historical imports for absorption."""

from pynbodyext.extensions.postprocessors.absorption import (
    SightlineAbsorption as SightlineAbsorption,
    absorption_line as absorption_line,
    column_density_distribution as column_density_distribution,
    sightline_absorption as sightline_absorption,
)

__all__ = ["SightlineAbsorption", "absorption_line", "column_density_distribution", "sightline_absorption"]
