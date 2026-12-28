"""Shared photometric band validation and integrated magnitudes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.util._particle_fields import check_field_names as _check_names

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _flux(mags: np.ndarray) -> np.ndarray:
    # Shift before exponentiation, even when every magnitude is far from zero.
    with np.errstate(over="ignore", under="ignore"):
        return 10.0 ** (-0.4 * (mags - mags.min(initial=np.inf)))


def validate(fields: tuple[str, ...], magnitudes: bool, zero_points: tuple[float, ...] | None) -> None:
    if not isinstance(fields, (tuple, list)) or not fields:
        raise ValueError("Supply at least one photometric field in a sequence.")
    _check_names(*fields)
    if len(set(fields)) != len(fields):
        raise ValueError("Photometric fields must be distinct.")
    if not isinstance(magnitudes, bool):
        raise ValueError("magnitudes and projected must be boolean.")
    if zero_points is not None:
        zp = np.asarray(zero_points)
        if magnitudes or zp.shape != (len(fields),) or zp.dtype.kind not in "iuf" or not np.isfinite(zp).all():
            raise ValueError("Use one finite zero point per linear field only.")


def bands(
    columns: Iterator[np.ndarray],
    order: np.ndarray,
    count: np.ndarray,
    starts: np.ndarray,
    *,
    magnitudes: bool,
    zero_points: tuple[float, ...] | None,
    radius_measure: Callable[[int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Pass complete input-order weights to the growth curve and grouped values to the bins."""
    rows = []
    for i, column in enumerate(columns):
        if radius_measure is not None:
            radius_measure(i, _flux(column) if magnitudes else column)
        values = column[order]
        row = np.full(len(count), np.nan)
        rows.append(row)
        for j in np.flatnonzero(count):
            data = values[starts[j] : starts[j + 1]]
            if magnitudes:
                row[j] = data.min() - 2.5 * math.log10(math.fsum(_flux(data)))
            else:
                light = math.fsum(data)
                if light:
                    zp = 0 if zero_points is None else zero_points[i]
                    row[j] = zp - 2.5 * math.log10(light)

    return np.stack(rows)
