"""Calibrated magnitudes and colours for existing radial memberships."""

from __future__ import annotations

import math
from collections.abc import Mapping  # noqa: TC003 - query result annotation
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units

from pynbodyext.util._particle_fields import gas_scalar

from ._measurements._radial import _radial_groups
from .arrays import BinsArray  # noqa: TC001 - query result annotation
from .extensions import BinQuery, derived
from .formation import _check_names

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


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


@dataclass(frozen=True)
class PhotometryQueries:
    """Band magnitudes and colours of consecutive pairs, in input order."""

    magnitude: Mapping[str, BinQuery[BinsArray]]
    color: Mapping[tuple[str, str], BinQuery[BinsArray]]


@dataclass(frozen=True)
class _Options:
    fields: tuple[str, ...]
    magnitudes: bool
    zero_points: tuple[float, ...] | None

    def __post_init__(self) -> None:
        validate(self)


def photometry(
    *fields: str, magnitudes: bool = False, zero_points: tuple[float, ...] | None = None
) -> PhotometryQueries:
    """Measure supplied luminosities or magnitudes in the current stellar selection."""
    options = _Options(fields, magnitudes, zero_points)
    zp = None if options.zero_points is None else tuple(map(float, options.zero_points))

    def query(i: int, color: bool) -> BinQuery[BinsArray]:
        return _band()(fields=fields, magnitudes=magnitudes, zero_points=zp, index=i, color=color)

    return PhotometryQueries(
        MappingProxyType({name: query(i, False) for i, name in enumerate(fields)}),
        MappingProxyType({(a, b): query(i, True) for i, (a, b) in enumerate(zip(fields, fields[1:], strict=False))}),
    )


def _measure(grid: BinNDResult, params: _Options) -> np.ndarray:
    sim = grid.sim
    if len(sim.star) != len(sim):
        raise ValueError("Select stars before measuring photometry.")
    groups = _radial_groups(sim, grid)
    rows = np.flatnonzero(groups >= 0)
    order = rows[np.argsort(groups[rows], kind="stable")]
    count = np.bincount(groups[rows], minlength=grid.nbins)
    starts = np.r_[0, count.cumsum()]
    return bands(sim, params, order, count, starts)[0]


@cache
def _band() -> Callable[..., BinQuery[BinsArray]]:
    @derived(name="photometry_band", version=1, ndim=1, axis=("rxy", "r"), raw=True, hidden=True)
    def band(
        grid: BinNDResult,
        *,
        fields: tuple[str, ...] = (),
        magnitudes: bool = False,
        zero_points: tuple[float, ...] | None = None,
        index: int = 0,
        color: bool = False,
    ) -> np.ndarray:
        options = _Options(fields, magnitudes, zero_points)
        if type(index) is not int or not isinstance(color, bool) or not 0 <= index < len(fields) - int(color):
            raise ValueError("Choose a valid band or adjacent colour.")
        mags = grid.queries.group(options, lambda: _measure(grid, options))
        return mags[index] - mags[index + 1] if color else mags[index]

    return band


def register() -> None:
    _band()
