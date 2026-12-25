"""Smooth-window bar measurements following Dehnen, Semczuk & Schönrich (2023).

The reference for automatic region selection is patternSpeed 0.6.3. Its
overlapping intervals have rank-based endpoints. They cannot be represented by
a partition assigning each star to exactly one radial bin.
"""

from pynbodyext.extensions.properties.bar_pattern_speed import (
    DehnenBar,
    DehnenResult,
    _centre as _centre,
    _direct as _direct,
    _edges as _edges,
    _fixed_region as _fixed_region,
    _grow as _grow,
    _intervals as _intervals,
    _Sample as _Sample,
    analyse_disc as analyse_disc,
    find_region as find_region,
    propagate_errors as propagate_errors,
    window_moments as window_moments,
)

__all__ = ["DehnenBar", "DehnenResult"]
