"""Spherical pressure support and circumgalactic gas budgets on half-open shells."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._freefall import _shells, shell_geometry
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.measurements.halo import CGM, measure_equilibrium, validate_equilibrium
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.gas import kelvin_cuts, temperature_cuts as _cuts
from pynbodyext.util._particle_fields import check_field_names as _check_names

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from pynbodyext.calculate.bins.measurements import ParticleInputs


@dataclass(frozen=True)
class EquilibriumQueries:
    """Enclosed mass, pressure support and optional gas cooling diagnostics."""

    radius: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Return the physical midpoint radius of each spherical shell in kpc.",
            "r is the arithmetic midpoint in physical kpc used to evaluate the pressure gradient and dynamical times.",
        )
    )
    enclosed_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum all selected mass inside the outer boundary of each spherical shell.",
            "Sum all selected mass at radii strictly below the shell's outer edge, in Msol.",
        )
    )
    enclosed_gas_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the gas mass enclosed by each shell's outer boundary.",
            "Sum gas mass strictly inside each shell's outer edge in Msol, including interior shells.",
        )
    )
    enclosed_stellar_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the stellar mass enclosed by each shell's outer boundary.",
            "Sum stellar mass strictly inside each shell's outer edge in Msol, using current particle masses.",
        )
    )
    gas_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the gas mass within each shell separately from its enclosed interior.",
            "Sum gas mass within each shell in Msol. This is a differential profile.",
        )
    )
    density: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide shell gas mass by the volume occupied by its gas elements.",
            "Compute ρ_shell = Σ m / Σ (m/ρ) for gas inside the shell in Msol/kpc³. The denominator is "
            "occupied gas volume.",
        )
    )
    pressure: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Compute the volume-weighted thermal pressure of the gas in each shell.",
            "Average thermal P over occupied gas volume using V_i = m_i/ρ_i. Default P_i = (γ−1) ρ_i u_i "
            "with γ = 5/3. Output units are Msol kpc⁻¹ Gyr⁻².",
        )
    )
    baryon_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide the enclosed gas and stellar mass by the total enclosed mass.",
            "Divide enclosed gas plus stellar mass by enclosed all-family mass at the outer edge. Other "
            "families enter only the denominator.",
        )
    )
    baryon_retention: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Normalize the enclosed baryon fraction by the supplied cosmic baryon fraction.",
            "At the outer edge divide (M_gas + M_star)/M_all by the supplied cosmic baryon fraction in (0, 1].",
        )
    )
    midpoint_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum all selected mass inside each shell's midpoint radius for the gravity estimate.",
            "M_mid is the mass of all selected particles strictly inside the shell's midpoint r, in Msol.",
        )
    )
    pressure_gradient: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Differentiate the shell pressure profile with respect to physical radius.",
            "Differentiate volume-averaged thermal P at shell midpoints with one-sided ends. Require two "
            "or more consecutive finite pressures. Units are Msol kpc⁻² Gyr⁻².",
        )
    )
    hydrostatic_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Infer enclosed mass from the thermal pressure gradient and gas density under hydrostatic equilibrium.",
            "M_HSE = −r² (dP/dr)/(G ρ_shell) in Msol assumes spherical thermal pressure support. Rising "
            "pressure gives negative estimates.",
        )
    )
    pressure_support: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide hydrostatic mass by the measured mass enclosed at the shell midpoint.",
            "Divide the thermal hydrostatic estimate −r² (dP/dr)/(G ρ_shell) by M_mid at the same radius. "
            "Unity corresponds to thermal balance.",
        )
    )
    free_fall_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Estimate local free-fall time from the enclosed mass at each shell midpoint.",
            "Use the local timescale sqrt(2 r³/(G M_mid)) in Gyr at physical midpoint r.",
        )
    )
    cooling_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Compute the mass-weighted cooling time of the cooling gas in each equilibrium shell.",
            "Return Σ m t_c / Σ m over cooling gas in Gyr. Use stored finite times or t_c = u/loss only "
            "for positive specific energy loss.",
        )
    )
    cooling_mass_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the fraction of shell gas mass contributing to the equilibrium cooling estimate.",
            "Divide shell gas mass admitted to the cooling average by shell gas mass. With a rate field "
            "only positive specific losses count.",
        )
    )
    cooling_to_free_fall: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide shell gas cooling time by the local free-fall time at the midpoint.",
            "Divide the mass-weighted mean time of cooling gas by sqrt(2 r³/(G M_mid)) at the shell midpoint.",
        )
    )


@dataclass(frozen=True)
class CGMPhaseQueries:
    """Budget and thermodynamic fields for one temperature interval."""

    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count gas elements in a selected temperature phase within each spherical shell.",
            "Count the gas elements in this temperature phase, with unit weight and zero for empty cells.",
        )
    )
    mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum gas mass in a selected temperature phase within each spherical shell.",
            "Sum m in Msol over the chosen phase in the shell. Empty phases contribute zero.",
        )
    )
    volume: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the occupied gas volumes in a temperature phase using mass divided by density.",
            "Sum m_i/ρ_i in kpc³ for gas in the chosen phase. This is occupied volume, independent of "
            "geometric shell volume.",
        )
    )
    mass_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Divide a temperature phase's gas mass by the shell's gas mass across all phases.",
            "Divide phase mass by all gas mass in the shell. A shell without gas mass gives NaN.",
        )
    )
    volume_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure a phase's share of the occupied gas volume across all phases in its shell.",
            "Divide Σ m_i/ρ_i in this phase by Σ m_i/ρ_i across all gas phases in the same shell. A zero "
            "denominator gives NaN.",
        )
    )
    emission_measure: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Integrate electron density times hydrogen density over the selected gas phase in each shell.",
            "Compute Σ n_e n_H V in cm⁻³ with V = m/ρ, using number densities in cm⁻³ and gas volumes in cm³.",
        )
    )
    temperature: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the mass-weighted gas temperature for one phase in each shell.",
            "Compute Σ m_i T_i / Σ m_i in K over this phase only. A phase with zero mass gives NaN.",
        )
    )
    entropy: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average the entropy proxy kT divided by electron density to the two-thirds power within a gas phase.",
            "Mass-average the individual proxies k_B T/n_e^(2/3) in keV cm². A positive-mass contributor "
            "with zero electron density invalidates the mean.",
        )
    )
    cooling_time: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Mass-average the cooling time of cooling gas in a selected phase and shell.",
            "Mass-average gas cooling times within this phase in Gyr. A rate field gives u/loss for "
            "positive specific losses only.",
        )
    )
    cooling_mass_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the fraction of a phase's gas mass contributing to its cooling-time estimate.",
            "Divide the mass entering the cooling mean by mass in this phase. For specific loss rates use "
            "only positive losses.",
        )
    )


@dataclass(frozen=True)
class CGMQueries:
    """One group of columns per phase, in increasing order of temperature."""

    phases: tuple[CGMPhaseQueries, ...]


def _check_cooling(time: str | None, rate: str | None) -> None:
    if time is not None and rate is not None:
        raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
    for name in (time, rate):
        if name is not None:
            _check_names(name)


@dataclass(frozen=True, kw_only=True)
class _Equilibrium:
    cosmic_baryon_fraction: float | None = None
    pressure_field: str | None = None
    mean_molecular_weight: float | None = None
    temperature_field: str = "temp"
    gamma: float = 5.0 / 3.0
    thermal_field: str = "u"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        _check_names(self.temperature_field)
        validate_equilibrium(self)


@dataclass(frozen=True, kw_only=True)
class _CGM:
    temperature_cuts: tuple[float, ...] = ()
    temperature_field: str = "temp"
    electron_field: str = "ne"
    hydrogen_field: str = "nH"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"
    phase: int = 0

    def __post_init__(self) -> None:
        _check_cooling(self.cooling_time_field, self.cooling_rate_field)
        _check_names(self.temperature_field, self.electron_field, self.hydrogen_field, self.thermal_field)
        _cuts(self.temperature_cuts)
        if type(self.phase) is not int or not 0 <= self.phase <= len(self.temperature_cuts):
            raise ValueError("Choose one temperature phase.")


_EQ = column_names(EquilibriumQueries, "equilibrium_")
_PHASE = column_names(CGMPhaseQueries, "cgm_")


@query_factory
def equilibrium(
    *,
    cosmic_baryon_fraction: float,
    pressure_field: str | None = None,
    mean_molecular_weight: float | None = None,
    temperature_field: str = "temp",
    gamma: float = 5.0 / 3.0,
    thermal_field: str = "u",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
) -> EquilibriumQueries:
    """Request pressure support and baryon retention on continuous half-open r shells.

    Parameters
    ----------
    cosmic_baryon_fraction : float
        Cosmic baryon fraction in (0, 1] used to normalize baryon retention.
    pressure_field : str, optional
        Gas thermal pressure field, mutually exclusive with mean_molecular_weight.
    mean_molecular_weight : float, optional
        Positive mean molecular weight for the ideal gas temperature route.
    temperature_field : str, optional
        Gas temperature field in K for that route, defaulting to temp.
    gamma : float, optional
        Adiabatic index greater than one for the specific energy route, defaulting to 5/3.
    thermal_field : str, optional
        Specific thermal energy field for pressure or cooling, defaulting to u.
    cooling_time_field : str, optional
        Gas cooling time field, mutually exclusive with cooling_rate_field.
    cooling_rate_field : str, optional
        Specific energy loss rate for inferring cooling time where the rate is positive.

    Returns
    -------
    EquilibriumQueries
        Enclosed masses, pressure support, baryon fractions, local free-fall times and optional
        cooling diagnostics.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    Use continuous half-open r shells and all gravitating families. At each midpoint M_HSE =
    -r² (dP/dr)/(G rho_gas), using volume-averaged pressure and gas mass divided by gas
    volume. The gradient requires adjacent populated shells. Baryon retention divides the
    enclosed gas-plus-stellar fraction by the cosmic baryon fraction. Set
    include_rightmost=False. Total masses at upper edges include all selected families
    strictly inside those edges.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.equilibrium(cosmic_baryon_fraction=0.16).hydrostatic_mass
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    options = _Equilibrium(
        cosmic_baryon_fraction=cosmic_baryon_fraction,
        pressure_field=pressure_field,
        mean_molecular_weight=mean_molecular_weight,
        temperature_field=temperature_field,
        gamma=gamma,
        thermal_field=thermal_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
    )
    return requests(EquilibriumQueries, _EQ, options)


@query_factory
def cgm(
    *,
    temperature_cuts: Any = (),
    temperature_field: str = "temp",
    electron_field: str = "ne",
    hydrogen_field: str = "nH",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> CGMQueries:
    """Select gas budgets and thermodynamic profiles by temperature phase in spherical shells.

    Parameters
    ----------
    temperature_cuts : array_like, optional
        Increasing phase boundaries, with bare values in K. Omit for one phase.
    temperature_field : str, optional
        Gas temperature field in K, defaulting to temp.
    electron_field : str, optional
        Physical electron number density field in cm^-3, defaulting to ne.
    hydrogen_field : str, optional
        Physical hydrogen number density field in cm^-3, defaulting to nH.
    cooling_time_field : str, optional
        Gas cooling time field, mutually exclusive with cooling_rate_field.
    cooling_rate_field : str, optional
        Specific energy loss per unit time. Only positive values enter the cooling average.
    thermal_field : str, optional
        Specific thermal energy used with cooling_rate_field, defaulting to u.

    Returns
    -------
    CGMQueries
        Use phases[i] to select the columns in the i-th interval, in increasing temperature
        order.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    On continuous half-open spherical shells, cuts in K divide gas into ordered phases with
    equality assigned to the hotter phase. Each mass fraction divides a phase's mass by the
    total gas mass of its own shell. Volume fractions instead use sums of mass/rho. Select
    gas only and set include_rightmost=False on the r axis. Only the requested
    quantities load particle fields. For example, mass requires temperature
    only when cuts are supplied. Volume needs density, entropy needs temperature
    and electron density, and emission measure needs density and both number
    densities.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.cgm(temperature_cuts=(1e5,)).phases[1].mass_fraction
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    cuts = kelvin_cuts(temperature_cuts)
    options = _CGM(
        temperature_cuts=cuts,
        temperature_field=temperature_field,
        electron_field=electron_field,
        hydrogen_field=hydrogen_field,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return CGMQueries(tuple(requests(CGMPhaseQueries, _PHASE, replace(options, phase=i)) for i in range(len(cuts) + 1)))


def _equilibrium(grid: ParticleInputs, params: _Equilibrium) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    gas = grid.sim.gas
    return measure_equilibrium(grid.sim, params, edges, gas_membership=membership[gas.get_index_list(grid.sim)])


def _phase(grid: ParticleInputs, params: _CGM, *, measure: Callable[[CGM], dict[str, np.ndarray]]) -> dict[str, Any]:
    """Evaluate one group across every phase, then pick the requested scalar fields."""
    base = replace(params, phase=0)

    def compute() -> dict[str, np.ndarray]:
        return measure(CGM(grid.sim, base, grid.axes[0], _cuts(base.temperature_cuts), grid))

    maps = grid.queries.group((measure, base), compute)
    return {key: field[:, params.phase] for key, field in maps.items()}


def register() -> None:
    register_columns(
        _EQ,
        _Equilibrium,
        _equilibrium,
        version=2,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(_EQ),
        docs=ColumnGroup(
            axis="r",
            factory=equilibrium,
            arguments='(cosmic_baryon_fraction=0.16, cooling_time_field="tcool")',
            result=EquilibriumQueries,
            inputs="all gravitating families and gas fields rho, specific energy u and cooling time tcool",
            notes="Use contiguous half-open spherical shells. Enclosed quantities include any core below the "
            "first edge. Ratios with nonpositive denominators give NaN.",
        ),
    )
    # Static particle requirements describe fixed field names. The option
    # fields below (temperature, electrons, hydrogen and cooling) are configurable.
    for columns, measure, fields, inputs in (
        (("count",), CGM.counts, ("pos",), "temperature temp"),
        (("mass", "mass_fraction"), CGM.mass_budget, ("pos", "mass"), "mass and temperature temp"),
        (
            ("volume", "volume_fraction"),
            CGM.volume_budget,
            ("pos", "mass", "rho"),
            "mass, density rho and temperature temp",
        ),
        (("temperature",), CGM.mean_temperature, ("pos", "mass"), "mass and temperature temp"),
        (("entropy",), CGM.entropy, ("pos", "mass"), "mass, temperature temp and electron density ne"),
        (
            ("emission_measure",),
            CGM.emission,
            ("pos", "mass", "rho"),
            "mass, density rho, temperature temp and number densities ne and nH",
        ),
        (
            ("cooling_time", "cooling_mass_fraction"),
            CGM.cooling,
            ("pos", "mass"),
            "mass, temperature temp and cooling time tcool",
        ),
    ):
        cooling = measure is CGM.cooling
        register_columns(
            {key: _PHASE[key] for key in columns},
            _CGM,
            partial(_phase, measure=measure),
            version=2,
            ndim=1,
            axis=("r",),
            condition=_shells,
            particles=fields,
            hidden=("cooling_time", "cooling_mass_fraction"),
            docs=ColumnGroup(
                axis="r",
                factory=cgm,
                arguments='(temperature_cuts=[1e6], cooling_time_field="tcool").phases[1]'
                if cooling
                else "(temperature_cuts=[1e6]).phases[1]",
                result=CGMPhaseQueries,
                sample="sim.gas",
                inputs="gas " + inputs,
                notes="Use contiguous half-open spherical shells on gas. Temperature cuts in K assign ties to the "
                "hotter phase. The example selects T ≥ 10⁶ K.",
            ),
        )
