"""Check shared field keys and preserve calculator parameters for recipe replay."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.kernels.values import _unit_text
from pynbodyext.util.arrays import lengths_in_kpc as _lengths


def _field_keys(fields: Mapping[str, str] | None, sources: Mapping[str, Any]) -> Mapping[str, str]:
    if fields is None:
        return {}
    if not isinstance(fields, Mapping) or any(
        k not in sources or not isinstance(v, str) or not v.strip() for k, v in fields.items()
    ):
        raise ValueError("Map each supplied input name to a nonempty field name.")
    return fields


def _freeze(node: Any, **params: Any) -> None:
    for key, raw in params.items():
        value = raw
        if isinstance(value, (np.ndarray, list)):
            value = np.asarray(value).tolist()
            if isinstance(value, list):
                value = tuple(value)
        setattr(node, key, value)
        record_init_value(node, key, value)


def _freeze_points(node: Any, *, preserve_units: bool = False) -> None:
    # Preserve actual coordinates in long, portable recipes.
    if not isinstance(node.points, np.ndarray):
        return
    if preserve_units and isinstance(node.points, SimArray) and units.has_unit(node.points):
        if node.point_units is not None:
            raise ValueError("Use point_units only for bare coordinates.")
        # Resolve cosmological factors only when the snapshot is known.
        node.point_units = _unit_text(node.points.units)
        node.points = np.asarray(node.points)
        record_init_value(node, "point_units", node.point_units)
    if node.points.size:
        node.points = _lengths(node.points).tolist()
    record_init_value(node, "points", node.points)


def _freeze_line(node: Any) -> None:
    from pynbodyext.util.arrays import scalar_in_units as _scalar
    from pynbodyext.util.rays import _point

    if isinstance(node.fields, str):
        raise ValueError("Use a sequence of scalar field names.")
    _freeze(
        node,
        seed=_point(node.seed),
        step=_scalar(node.step, "kpc", "step"),
        length=_scalar(node.length, "kpc", "length"),
        fields=tuple(node.fields),
    )


def _freeze_lensing(node: Any) -> None:
    from pynbodyext.kernels.lensing import _critical, _sheet

    # Infinity is a valid distance limit but cannot appear in JSON recipes.
    critical = _critical(node.sigma_crit)
    node.sigma_crit = "foreground" if np.isposinf(critical) else critical
    node.background = _sheet(node.background)
    for key in ("sigma_crit", "background"):
        record_init_value(node, key, getattr(node, key))
