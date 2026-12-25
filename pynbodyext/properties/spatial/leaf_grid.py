"""Historical imports for leaf grid."""

from pynbodyext.extensions._shared.leaf_grid import (
    _OCTANTS as _OCTANTS,
    _RESERVED as _RESERVED,
    _field as _field,
    _locate as _locate,
    _trace as _trace,
    leaf_deposit as leaf_deposit,
    leaf_gradient as leaf_gradient,
    leaf_ray as leaf_ray,
    leaf_sample as leaf_sample,
)
from pynbodyext.extensions.properties.leaf_grid import LeafGrid as LeafGrid

__all__ = ["LeafGrid", "leaf_deposit", "leaf_sample", "leaf_ray", "leaf_gradient"]
