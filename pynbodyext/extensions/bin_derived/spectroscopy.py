"""Thermal and emission-weighted observables from hot gas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._groups import column_names, register_columns, requests
from pynbodyext.calculate.bins._measurements._spectroscopy import inputs, measure
from pynbodyext.calculate.bins._projection import CARTESIAN_PLANES, _grid, cartesian
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.extensions import BinQuery  # noqa: TC001 - public result annotations
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.util.arrays import scalar_in_units as _scalar

if TYPE_CHECKING:
    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


@dataclass(frozen=True, kw_only=True)
class _Options:
    min_temperature: float | None = None
    max_temperature: float | None = None
    electron_field: str = "ne"
    hydrogen_field: str = "nH"
    temperature_field: str = "temp"
    xray_coefficient_field: str | None = None
    emissivity_field: str | None = None

    def __post_init__(self) -> None:
        if self.min_temperature is None:
            raise ValueError("Choose an explicit min_temperature with queries.spectroscopy().")
        if self.xray_coefficient_field is not None and self.emissivity_field is not None:
            raise ValueError("Specify only one X-ray field.")
        fields = [self.electron_field, self.hydrogen_field, self.temperature_field]
        fields.extend(v for v in (self.xray_coefficient_field, self.emissivity_field) if v is not None)
        if any(not isinstance(v, str) or not v.strip() for v in fields):
            raise ValueError("Gas field names must be nonempty strings.")


@dataclass(frozen=True)
class SpectroscopicQueries:
    """Hot gas measurements, using an explicit lower-inclusive temperature threshold."""

    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count gas elements in the selected temperature interval in each projected pixel.",
            "Count assigned gas elements passing the temperature cuts, independent of their luminosities.",
        )
    )
    mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the mass of temperature-selected gas in each projected pixel.",
            "Sum the masses in Msol of the temperature-selected gas elements in each pixel.",
        )
    )
    spectroscopic_weight: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum electron density squared times gas volume divided by (kT)^(3/4) in each pixel.",
            "Sum n_e² V (k_B T)^(−3/4) in cm⁻³ keV⁻³/⁴, taking the thermal energy in keV.",
        )
    )
    spectroscopic_temperature: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Average gas temperatures using spectroscopic weights proportional to electron density "
            "squared times volume divided by (kT)^(3/4).",
            "The spectroscopic-like proxy is Σ w T / Σ w in K with w = n_e² V (k_B T)^(−3/4). It is an "
            "approximation to a spectral fit.",
        )
    )
    mass_weighted_temperature: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Average the selected gas temperature in each pixel using gas masses as weights.",
            "Compute Σ m T / Σ m in K, weighting individual selected elements by gas mass.",
        )
    )
    emission_measure: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Integrate electron density times hydrogen density over temperature-selected gas in each pixel.",
            "The volume-integrated emission measure is Σ n_e n_H V in cm⁻³. It is independent of the "
            "specified X-ray coefficient.",
        )
    )
    emission_weighted_temperature: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Average projected gas temperatures using emission measure as the weight.",
            "Compute Σ w T / Σ w in K for w = n_e n_H V, using the volume-integrated emission measure of each element.",
        )
    )
    velocity: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the mean line-of-sight gas velocity weighted by emission measure or X-ray luminosity.",
            "Compute Σ w v_los / Σ w in km/s along the remaining axis. A specified X-ray band uses "
            "luminosity weights, otherwise use n_e n_H V.",
        )
    )
    dispersion: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the line-of-sight velocity spread of gas weighted by emission measure or X-ray luminosity.",
            "Compute sqrt(Σ w (v_los − mean)² / Σ w) in km/s along the remaining axis, weighted by band "
            "luminosity if supplied or by n_e n_H V otherwise.",
        )
    )
    xray_luminosity: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum X-ray luminosity from gas in the selected temperature interval in each pixel.",
            "Sum ε V in erg/s for the supplied band, using volume emissivity ε directly or ε = n_e n_H Λ "
            "from a band coefficient Λ.",
        )
    )
    xray_temperature: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Average the selected gas temperatures using the supplied X-ray band's luminosity as weight.",
            "Compute Σ L T / Σ L in K with L the luminosity of each gas element in the supplied X-ray band.",
        )
    )


_NAMES = column_names(SpectroscopicQueries, "spectroscopy_")


@query_factory
def spectroscopy(
    *,
    min_temperature: float | str,
    max_temperature: float | str | None = None,
    electron_field: str = "ne",
    hydrogen_field: str = "nH",
    temperature_field: str = "temp",
    xray_coefficient_field: str | None = None,
    emissivity_field: str | None = None,
) -> SpectroscopicQueries:
    """Select projected temperatures, luminosity and velocity moments for gas in a temperature interval.

    Parameters
    ----------
    min_temperature : float or str
        Inclusive lower temperature threshold, in K for bare values.
    max_temperature : float or str, optional
        Exclusive upper temperature threshold, in K for bare values. Omit for no upper cut.
    electron_field : str, optional
        Electron number density field in cm^-3, defaulting to ne.
    hydrogen_field : str, optional
        Hydrogen number density field in cm^-3, defaulting to nH.
    temperature_field : str, optional
        Gas temperature field in K, defaulting to temp.
    xray_coefficient_field : str, optional
        Band coefficient in erg cm^3 s^-1. Use this or emissivity_field for X-ray requests.
    emissivity_field : str, optional
        Band volume emissivity in erg s^-1 cm^-3.

    Returns
    -------
    SpectroscopicQueries
        Hot gas mass, emission measures, weighted temperatures, velocity moments and optional
        X-ray fields.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    For gas in [min_temperature, max_temperature) K, average temperature with weights n_e² V
    (k_B T)^(-3/4) using k_B T in keV. The projected velocity moments use emission measure
    n_e n_H V unless an X-ray band is supplied, in which case they use band luminosity. Use
    two Cartesian axes for the gas projection.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.spectroscopy(min_temperature=1e6).spectroscopic_temperature
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    settings = _Options(
        min_temperature=_scalar(min_temperature, "K", "min_temperature"),
        max_temperature=None if max_temperature is None else _scalar(max_temperature, "K", "max_temperature"),
        electron_field=electron_field,
        hydrogen_field=hydrogen_field,
        temperature_field=temperature_field,
        xray_coefficient_field=xray_coefficient_field,
        emissivity_field=emissivity_field,
    )
    return requests(SpectroscopicQueries, _NAMES, settings)


def _maps(grid: ParticleInputs, params: _Options) -> dict[str, Any]:
    volume, temp = inputs(grid.sim, params)
    data, group = _grid(grid.sim, grid)
    return measure(grid.sim, params, volume, temp, data, group, grid.shape_bins)


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _maps,
        version=1,
        condition=cartesian,
        coordinates=CARTESIAN_PLANES,
        ndim=2,
        particles=("mass", "rho", "vel"),
        hidden=tuple(_NAMES),
        docs=ColumnGroup(
            axis="xy",
            factory=spectroscopy,
            arguments='(min_temperature=1e6, emissivity_field="emission")',
            result=SpectroscopicQueries,
            sample="sim.gas",
            inputs="gas mass, rho, temp, number densities ne and nH, velocities and X-ray emissivity emission in "
            "erg s⁻¹ cm⁻³",
            notes="Use Cartesian gas pixels with min_temperature ≤ T < max_temperature (K), omitting the upper "
            "cut by default. V = m/ρ is gas volume. A zero total weight gives NaN for the associated "
            "mean.",
        ),
    )
