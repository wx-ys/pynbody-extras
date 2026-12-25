"""Per-particle Jeans scales and mass-weighted radial measurements."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._jeans import evaluate, validate
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


@dataclass(frozen=True, kw_only=True)
class _Options:
    sound_speed_field: str = "cs"
    sound_speed_model: str = "supplied"
    dispersion_field: str | None = None
    length_field: str | None = None
    length_factor: float = 1.0
    mass_field: str | None = None
    resolution_length: float | None = None
    resolution_mass: float | None = None
    min_length_ratio: float = 1.0
    min_mass_ratio: float = 1.0

    def __post_init__(self) -> None:
        validate(self)


@dataclass(frozen=True)
class JeansQueries:
    """Gas resolution profiles on r or rxy."""

    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count the gas elements sampled for the Jeans analysis in each radial bin.",
            "Count assigned gas elements, requiring positive density and mass for the local estimates.",
        )
    )
    mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the gas mass used to weight Jeans measurements in each radial bin.",
            "Sum m in Msol over the gas elements used in this radial bin.",
        )
    )
    jeans_length: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average the local Jeans lengths of gas elements in each radial bin.",
            "Report Σ m λ_J / Σ m in physical kpc over the radial bin.",
        )
    )
    jeans_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average the local Jeans masses of gas elements in each radial bin.",
            "Report Σ m M_J / Σ m in Msol over the radial bin.",
        )
    )
    length_ratio: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average each gas element's Jeans length divided by its resolution length.",
            "Mass-average λ_J/Δx over particles. The default length Δx is (m/ρ)^(1/3).",
        )
    )
    mass_ratio: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average each gas element's Jeans mass divided by its resolution mass.",
            "Mass-average M_J/Δm over particles. The default resolution mass Δm is the individual gas mass.",
        )
    )
    unresolved_mass_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the fraction of gas mass failing either the length or mass resolution criterion.",
            "Divide mass failing either λ_J/Δx ≥ min_length_ratio or M_J/Δm ≥ min_mass_ratio by total gas "
            "mass. Each threshold defaults to one.",
        )
    )


_NAMES = column_names(JeansQueries, "jeans_", mass="jeans_gas_mass")


@query_factory
def jeans(
    *,
    sound_speed_field: str = "cs",
    sound_speed_model: str = "supplied",
    dispersion_field: str | None = None,
    length_field: str | None = None,
    length_factor: float = 1.0,
    mass_field: str | None = None,
    resolution_length: float | str | None = None,
    resolution_mass: float | str | None = None,
    min_length_ratio: float = 1.0,
    min_mass_ratio: float = 1.0,
) -> JeansQueries:
    """Measure Jeans scales for each gas element before mass-weighting in shells.

    Parameters
    ----------
    sound_speed_field : str, optional
        Supplied gas sound speed field, defaulting to cs.
    sound_speed_model : str, optional
        Nonempty label identifying the sound speed convention, defaulting to supplied.
    dispersion_field : str, optional
        Three-dimensional random velocity dispersion field for extra support.
    length_field : str, optional
        Spatial resolution field. Omit for the cube root of cell volume or a fixed
        resolution_length.
    length_factor : float, optional
        Positive multiplier for length_field only, defaulting to one.
    mass_field : str, optional
        Mass resolution field. Omit for the gas element mass or a fixed resolution_mass.
    resolution_length : float or str, optional
        Fixed spatial resolution, in kpc for bare values. Mutually exclusive with length_field.
    resolution_mass : float or str, optional
        Fixed mass resolution, in Msol for bare values. Mutually exclusive with mass_field.
    min_length_ratio : float, optional
        Nonnegative minimum ratio of Jeans length to spatial resolution, defaulting to one.
    min_mass_ratio : float, optional
        Nonnegative minimum ratio of Jeans mass to mass resolution, defaulting to one.

    Returns
    -------
    JeansQueries
        Mass-weighted Jeans scales and resolution ratios, counts, gas masses and unresolved mass
        fractions.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    For each gas element lambda_J = c_eff sqrt(pi/(G rho)) and M_J = pi rho lambda_J³/6.
    Mass-weight the local scales in r or rxy bins. Use positive density and a sound speed.
    An optional 3D random velocity dispersion contributes dispersion²/3 to c_eff². Select
    gas alone. A gas element must meet both resolution thresholds to count as resolved.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.jeans().jeans_mass
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    params = _Options(
        sound_speed_field=sound_speed_field,
        sound_speed_model=sound_speed_model,
        dispersion_field=dispersion_field,
        length_field=length_field,
        length_factor=length_factor,
        mass_field=mass_field,
        resolution_length=None if resolution_length is None else _scalar(resolution_length, "kpc", "resolution_length"),
        resolution_mass=None if resolution_mass is None else _scalar(resolution_mass, "Msol", "resolution_mass"),
        min_length_ratio=min_length_ratio,
        min_mass_ratio=min_mass_ratio,
    )
    return requests(JeansQueries, _NAMES, params)


def _measure(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
    return evaluate(grid.sim, grid, params)["profile"]


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _measure,
        version=1,
        ndim=1,
        axis=("r", "rxy"),
        particles=("mass", "rho"),
        docs=ColumnGroup(
            axis="r",
            factory=jeans,
            result=JeansQueries,
            sample="sim.gas",
            inputs="gas mass, density rho and thermal sound speed cs",
            notes="Compute λ_J = c_eff sqrt(π/(G ρ)) and M_J = π ρ λ_J³/6 per gas element. Optionally add "
            "unresolved 3D dispersion σ via c_eff² = cs² + σ²/3 before binning.",
        ),
    )
