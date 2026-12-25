"""Shared photometric band validation and integrated magnitudes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util._particle_fields import check_field_names as _check_names, gas_scalar

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap


def _flux(mags: np.ndarray) -> np.ndarray:
    # Shift before exponentiation, even when every magnitude is far from zero.
    with np.errstate(over="ignore", under="ignore"):
        return 10.0 ** (-0.4 * (mags - mags.min(initial=np.inf)))


def validate(params: Any) -> None:
    if not isinstance(params.fields, (tuple, list)) or not params.fields:
        raise ValueError("Supply at least one photometric field in a sequence.")
    _check_names(*params.fields)
    if len(set(params.fields)) != len(params.fields):
        raise ValueError("Photometric fields must be distinct.")
    if not isinstance(params.magnitudes, bool):
        raise ValueError("magnitudes and projected must be boolean.")
    if params.zero_points is not None:
        zp = np.asarray(params.zero_points)
        if (
            params.magnitudes
            or zp.shape != (len(params.fields),)
            or zp.dtype.kind not in "iuf"
            or not np.isfinite(zp).all()
        ):
            raise ValueError("Use one finite zero point per linear field only.")


def bands(
    sim: SimSnap,
    params: Any,
    order: np.ndarray,
    count: np.ndarray,
    starts: np.ndarray,
    radius_measure: Callable[[int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, Any]:
    mags = np.full((len(params.fields), len(count)), np.nan)
    target: Any = "1"
    if not params.magnitudes:
        with sim.lazy_derive_off:
            first = sim[params.fields[0]]
        if units.has_unit(first):
            target = first.units
    for i, name in enumerate(params.fields):
        values = gas_scalar(sim, name, target, signed=params.magnitudes)[order]
        if radius_measure is not None:
            radius_measure(i, _flux(values) if params.magnitudes else values)
        for j in np.flatnonzero(count):
            data = values[starts[j] : starts[j + 1]]
            if params.magnitudes:
                mags[i, j] = data.min() - 2.5 * math.log10(math.fsum(_flux(data)))
            else:
                light = math.fsum(data)
                if light:
                    zp = 0 if params.zero_points is None else params.zero_points[i]
                    mags[i, j] = zp - 2.5 * math.log10(light)

    return mags, target
