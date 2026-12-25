"""Projected annular lensing with measured mass inside the first bin edge."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pynbodyext.calculate.bins._groups import register_columns, requests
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

    annular_mass: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    sigma: BinQuery[BinsArray]
    mean_sigma: BinQuery[BinsArray]
    delta_sigma: BinQuery[BinsArray]
    kappa: BinQuery[BinsArray]
    tangential_shear: BinQuery[BinsArray]


_NAMES = {key: "lensing_" + key for key in LensingQueries.__annotations__}
_NAMES["delta_sigma"] = "delta_sigma"


@query_factory
def lensing(sigma_crit: float | str, *, background: float | str = 0.0) -> LensingQueries:
    """Compute lensing using physical surface density in Msol/kpc².

    A foreground source has zero lensing efficiency.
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
    )
