"""Calibrated magnitudes and colours for existing radial memberships."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - query result annotation
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from pynbodyext.calculate.bins._column_docs import Column, ColumnGroup
from pynbodyext.calculate.bins._measurements._radial import _radial_groups
from pynbodyext.calculate.bins._particle_inputs import particle_kernel
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - query result annotation
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.photometry import bands, validate
from pynbodyext.util._stellar_inputs import band_columns

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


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
        validate(self.fields, self.magnitudes, self.zero_points)


@query_factory
def photometry(
    *fields: str, magnitudes: bool = False, zero_points: tuple[float, ...] | None = None
) -> PhotometryQueries:
    """Measure supplied luminosities or magnitudes in the current stellar selection.

    Parameters
    ----------
    *fields : str
        One or more distinct stellar band fields in the intended colour order.
    magnitudes : bool, optional
        Inputs are magnitudes if True. The default expects linear fluxes.
    zero_points : tuple of float, optional
        One finite zero point per linear input field. Defaults to zero.

    Returns
    -------
    PhotometryQueries
        Magnitude requests keyed by band and colour requests keyed by consecutive band pairs.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    In a stellar r or rxy bin add fluxes before taking magnitudes. Linear inputs give m =
    zero_point - 2.5 log10(sum(flux)). With magnitudes=True, add relative fluxes 10^(-0.4
    m_i). Consecutive colours subtract the second integrated magnitude from the first.
    Select stars only. Empty and zero-light bins give NaN.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("rxy", edges=[0, 1, 2])
    >>> key = grid.queries.photometry("g", "r").color["g", "r"]
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    options = _Options(fields, magnitudes, zero_points)
    zp = None if options.zero_points is None else tuple(map(float, options.zero_points))

    def query(i: int, color: bool) -> BinQuery[BinsArray]:
        return _band()(fields=fields, magnitudes=magnitudes, zero_points=zp, index=i, color=color)

    return PhotometryQueries(
        MappingProxyType({name: query(i, False) for i, name in enumerate(fields)}),
        MappingProxyType({(a, b): query(i, True) for i, (a, b) in enumerate(zip(fields, fields[1:], strict=False))}),
    )


def _measure(grid: ParticleInputs, params: _Options) -> np.ndarray:
    sim = grid.sim
    if len(sim.star) != len(sim):
        raise ValueError("Select stars before measuring photometry.")
    groups = _radial_groups(sim, grid)
    rows = np.flatnonzero(groups >= 0)
    order = rows[np.argsort(groups[rows], kind="stable")]
    count = np.bincount(groups[rows], minlength=grid.nbins)
    starts = np.r_[0, count.cumsum()]
    columns, _ = band_columns(sim, params.fields, params.magnitudes)
    return bands(columns, order, count, starts, magnitudes=params.magnitudes, zero_points=params.zero_points)


@cache
def _band() -> Callable[..., BinQuery[BinsArray]]:
    example = ColumnGroup(
        axis="rxy",
        factory=photometry,
        arguments='("blue")',
        sample="sim.star",
        inputs="a stellar linear luminosity field blue",
        notes="Use consecutive bands for colours. For magnitude inputs enable magnitudes=True to sum "
        "10^(−0.4 mag) before converting back.",
    )

    @derived(name="photometry_band", version=1, ndim=1, axis=("rxy", "r"), raw=True, hidden=True)
    @example.document(
        "magnitude",
        Column(
            "Compute a stellar magnitude or the colour difference between consecutive bands in each radial bin.",
            "Compute ZP − 2.5 log10(Σ L) per radial bin for linear luminosities, with zero point ZP "
            "defaulting to zero. Empty or zero-light bins give NaN.",
            selector='magnitude["blue"]',
        ),
    )
    @particle_kernel
    def band(
        grid: ParticleInputs,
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
