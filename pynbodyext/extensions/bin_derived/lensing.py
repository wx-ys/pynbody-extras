"""Projected annular lensing with measured mass inside the first bin edge."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._lensing import measure
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.lensing import _critical, _sheet


@dataclass(frozen=True, kw_only=True)
class _Options:
    sigma_crit: float | str | None = None
    background: float = 0.0


@dataclass(frozen=True)
class LensingQueries:
    """Finite-annulus densities, convergence and tangential shear at the outer edge."""

    annular_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the projected lens mass assigned to each annulus.",
            "Sum selected mass assigned to this annulus in Msol before any background correction.",
        )
    )
    enclosed_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Accumulate projected mass through each outer edge, including mass inside the innermost boundary.",
            "Add cumulative annular masses through b to projected mass inside the first edge, in Msol.",
        )
    )
    sigma: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the projected surface density in each annulus after subtracting the supplied background.",
            "Σ = M_ring/[π(b²−a²)] − background. Subtraction changes convergence but cancels from excess "
            "surface density.",
        )
    )
    mean_sigma: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure background-subtracted mean surface density within each annulus's outer edge.",
            "Σ_mean = M_projected(enclosed to b)/(π b²) − background. Include mass interior to the grid.",
        )
    )
    delta_sigma: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Subtract the annular surface density from the mean surface density inside its outer edge.",
            "ΔΣ = Σ_mean(enclosed to b) − Σ_ring. A uniform surface density offset cancels.",
        )
    )
    kappa: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Compute convergence by dividing background-subtracted annular density by the critical surface density.",
            "κ = Σ_ring/Σ_crit after subtracting background. A foreground source has infinite critical "
            "density and zero convergence.",
        )
    )
    tangential_shear: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide excess surface density by the critical surface density to estimate tangential shear.",
            "γ_t = (Σ_mean − Σ_ring)/Σ_crit at outer edge b. This is shear before any reduced-shear correction.",
        )
    )


_NAMES = column_names(LensingQueries, "lensing_", delta_sigma="delta_sigma")


@query_factory
def lensing(sigma_crit: float | str, *, background: float | str = 0.0) -> LensingQueries:
    """Request annular surface densities, convergence and tangential shear for a supplied critical density.

    Parameters
    ----------
    sigma_crit : float or str
        Critical surface density in physical Msol/kpc² for bare values. Use "foreground" for
        zero efficiency.
    background : float or str, optional
        Uniform surface density to subtract, in physical Msol/kpc² for bare values. Defaults to
        zero.

    Returns
    -------
    LensingQueries
        Annular and enclosed masses, surface densities, convergence and tangential shear at
        outer edges.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    For contiguous rxy annuli use physical Msol/kpc². At outer radius R, gamma_t =
    (M_enclosed/(pi R²) - Sigma_annulus)/Sigma_crit, including the core below the first bin.
    A constant background cancels in shear but shifts convergence to (Sigma_annulus -
    background)/Sigma_crit.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("rxy", edges=[0, 1, 2])
    >>> key = grid.queries.lensing(sigma_crit=1e9).tangential_shear
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    critical = _critical(sigma_crit)
    return requests(
        LensingQueries,
        _NAMES,
        _Options(sigma_crit="foreground" if np.isinf(critical) else critical, background=_sheet(background)),
    )


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        measure,
        version=1,
        ndim=1,
        axis=("rxy",),
        particles=("pos", "mass"),
        hidden=("kappa", "tangential_shear"),
        docs=ColumnGroup(
            axis="rxy",
            factory=lensing,
            arguments='("1e9 Msol kpc^-2")',
            result=LensingQueries,
            inputs="the intended foreground lens mass selection",
            notes="Use contiguous projected annuli with edges a and b in physical kpc and include all intended "
            "lens mass along the line of sight. Σ and Σ_crit use Msol/kpc².",
        ),
    )
