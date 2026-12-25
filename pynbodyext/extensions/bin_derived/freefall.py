"""Spherical gravitating mass and free-fall diagnostics at particles or shell midpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._freefall import _shells, evaluate, shell_geometry, validate
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


@dataclass(frozen=True, kw_only=True)
class _Options:
    boundary: Literal["strict", "inclusive"] = "strict"
    definition: Literal["mean_density", "local"] = "mean_density"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"

    def __post_init__(self) -> None:
        validate(self.boundary, self.definition)
        if self.cooling_time_field is not None and self.cooling_rate_field is not None:
            raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
        for name in (self.thermal_field, self.cooling_time_field, self.cooling_rate_field):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError("Cooling and thermal inputs must be nonempty field names.")
        if self.thermal_field is None:
            raise ValueError("Specify a thermal field.")


@dataclass(frozen=True)
class FreeFallQueries:
    """Gravity at shell midpoints and matched cooling measurements on gas."""

    radius: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Return the shell midpoint radii in physical kpc used to evaluate free fall.",
            "Use the arithmetic midpoint of each pair of edges in physical kpc.",
        )
    )
    enclosed_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the mass within each midpoint radius using the selected strict or inclusive boundary.",
            "Measure M(<r) in Msol at shell midpoints. Set boundary='inclusive' to include equal-radius ties.",
        )
    )
    free_fall_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate gravitational free-fall time at each shell midpoint using the selected definition.",
            "Report the nonnegative root in Gyr at each shell midpoint.",
        )
    )
    cooling_mass_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the fraction of shell gas mass with a finite cooling time.",
            "Divide gas mass with a finite cooling time by all gas mass in the shell. With a loss rate, "
            "require a positive specific loss.",
        )
    )
    cooling_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average finite gas cooling times within each spherical shell.",
            "Compute the gas-mass-weighted mean of finite cooling times in Gyr. With a supplied specific "
            "loss rate L > 0 use t_c = u/L.",
        )
    )
    cooling_to_free_fall: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide the shell's mean cooling time by the free-fall time evaluated at its midpoint.",
            "Divide the gas-mass-weighted mean of finite cooling times by t_ff at the shell midpoint. "
            "Individual particle free-fall times do not enter this ratio.",
        )
    )
    paired_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum gas mass with both finite cooling and finite particle free-fall times.",
            "Sum gas mass in Msol where both t_c and t_ff evaluated at each particle's own radius are finite.",
        )
    )
    mean_cooling_to_free_fall: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average the individual gas particles' cooling-to-free-fall time ratios within each shell.",
            "Compute Σ m_i (t_c,i/t_ff,i) / Σ m_i over gas with both times finite at its own radius. Each "
            "particle is divided before averaging.",
        )
    )
    ratio_of_means: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide the mass-weighted mean cooling time by the mean free-fall time of the same gas particles.",
            "Compute Σ m_i t_c,i / Σ m_i t_ff,i on the same paired gas particles. Use each particle's "
            "radius for t_ff,i and divide only after summation.",
        )
    )


_NAMES = column_names(FreeFallQueries, "free_fall_")


@query_factory
def free_fall(
    *,
    boundary: Literal["strict", "inclusive"] = "strict",
    definition: Literal["mean_density", "local"] = "mean_density",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> FreeFallQueries:
    """Compare gas cooling with gravitational free fall at shell midpoints or individual gas positions.

    Parameters
    ----------
    boundary : {"strict", "inclusive"}, optional
        Use M(<r) by default. Inclusive counts mass exactly at r.
    definition : {"mean_density", "local"}, optional
        Choose the mean-density convention by default or the local dynamical time.
    cooling_time_field : str, optional
        Gas cooling time field, mutually exclusive with cooling_rate_field.
    cooling_rate_field : str, optional
        Specific energy loss per unit time for the thermal energy route.
    thermal_field : str, optional
        Specific thermal energy field, defaulting to u.

    Returns
    -------
    FreeFallQueries
        Midpoint mass and free-fall time, shell cooling diagnostics and paired particle ratios.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    On continuous half-open r shells use all gravitating mass inside the arithmetic midpoint
    r, including the unbinned core. The default strict boundary excludes equality. With
    enclosed mass M, t_ff² equals pi² r³/(8 G M) for mean_density or 2 r³/(G M) for local.
    Cooling ratios require gas cooling data. Use include_rightmost=False. Both the mean of
    ratios and the ratio of means restrict to gas with two defined times.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.free_fall(definition="local").free_fall_time
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    options = _Options(
        boundary=boundary,
        definition=definition,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return requests(FreeFallQueries, _NAMES, options)


def _measure(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    return evaluate(grid.sim, params, edges, membership=membership)


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _measure,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(key for key in _NAMES if key not in ("free_fall_time", "radius", "enclosed_mass")),
        docs=ColumnGroup(
            axis="r",
            factory=free_fall,
            arguments='(cooling_time_field="tcool")',
            result=FreeFallQueries,
            inputs="all gravitating families, masses and gas cooling times tcool",
            notes="Use contiguous half-open spherical shells. At physical radius r, t_ff² = C r³/(G M), with C "
            "= π²/8 by default or 2 for definition='local'. All selected mass inside r contributes. Zero "
            "enclosed mass gives NaN.",
        ),
    )
