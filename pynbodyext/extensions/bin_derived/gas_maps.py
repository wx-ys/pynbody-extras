"""Scalar projected gas queries on Cartesian grids and coverage on a measured column."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from pynbody import units

from pynbodyext.calculate.bins import _projection
from pynbodyext.calculate.bins._column_docs import Column, ColumnGroup, column_metadata
from pynbodyext.calculate.bins._measurements import _gas_maps as _maps
from pynbodyext.calculate.bins._particle_inputs import ParticleColumn, particle_kernel
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public query annotations
from pynbodyext.calculate.bins.extensions import BinQuery, _request, derived
from pynbodyext.calculate.bins.registries import DEFAULT_REGISTRY
from pynbodyext.calculate.bins.science import query_factory
from pynbodyext.kernels.gas import temperature_cuts
from pynbodyext.util.arrays import scalar_in_units

if TYPE_CHECKING:
    from pynbody.array import SimArray

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _query(name: str, **params: Any) -> BinQuery[BinsArray]:
    spec = DEFAULT_REGISTRY.definition(name)
    if spec is None:
        raise ValueError(f"Missing map query definition for {name!r}.")
    return _request(spec, params)


def _require_field(field: str) -> None:
    if not isinstance(field, str) or not field.strip():
        raise ValueError("Gas map queries require nonempty field names.")


_SZ = {
    "optical_depth": Column(
        "Integrate the Thomson scattering optical depth of the projected gas.",
        "Thomson depth τ = σ_T Σ n_e V / A is dimensionless, with electron number density n_e and "
        "Thomson cross section σ_T.",
    ),
    "compton_y": Column(
        "Measure the thermal Sunyaev-Zeldovich Compton y parameter from projected electron pressure.",
        "Thermal SZ y = σ_T Σ n_e V k_B T / (A m_e c²) is dimensionless. Use electron number "
        "densities and absolute gas temperatures.",
    ),
    "ksz_delta_t_over_t": Column(
        "Estimate the fractional temperature shift from the kinetic Sunyaev-Zeldovich effect.",
        "Kinetic SZ ΔT/T = −σ_T Σ n_e V v_los / (A c). Positive velocity along the unused axis gives "
        "a negative contribution.",
    ),
}
_XRAY = {
    "xray_luminosity": Column(
        "Sum the source-frame X-ray power emitted by gas in each projected pixel.",
        "Compute L = Σ ε V in erg/s. The caller supplies the emission model and energy band.",
    ),
    "xray_surface_brightness": Column(
        "Divide source-frame X-ray luminosity by four pi times the physical pixel area.",
        "Compute Σ ε V / (4π A) in erg s⁻¹ cm⁻² sr⁻¹ for physical area A. Absorption and cosmological "
        "dimming are omitted.",
    ),
}


@dataclass(frozen=True)
class GasProjectionQueries:
    """Request one scalar SZ or source-frame X-ray map from a common calculation."""

    pixel_area: ClassVar[str] = "pixel_area"
    count: ClassVar[str] = "count"
    sz: bool
    electron_field: str
    temperature_field: str
    hydrogen_field: str
    xray_coefficient_field: str | None
    emissivity_field: str | None

    def __post_init__(self) -> None:
        _maps.validate_projection(self)
        _require_field(self.electron_field)
        _require_field(self.hydrogen_field)

    def _require(self, name: str) -> None:
        if name in _SZ and not self.sz:
            raise ValueError("Enable SZ to select this map.")
        if name in _XRAY and self.emissivity_field is None and self.xray_coefficient_field is None:
            raise ValueError("Supply an X-ray coefficient or emissivity field to select this map.")

    def _select(self, name: str) -> BinQuery[BinsArray]:
        self._require(name)
        return _query(name, **asdict(self))

    @property
    def optical_depth(self) -> BinQuery[BinsArray]:
        """Request the Thomson optical depth of the projected gas.

        Returns
        -------
        BinQuery
            Select a dimensionless field in grid axis order.

        Notes
        -----
        For physical pixel area A, tau = sigma_T sum(n_e V) / A, with
        V = mass / rho. Each particle contributes to its centre pixel.
        The shared SZ calculation uses gas electron density, temperature
        and velocity along the omitted Cartesian axis. Empty pixels give zero.

        Examples
        --------
        Use a live gas grid with one particle of volume 2 cm^3 at
        n_e = 3 cm^-3 in a 2 cm^2 pixel and one empty pixel.

        >>> import numpy as np
        >>> maps = grid.queries.gas_projection()
        >>> tau = grid[maps.optical_depth]
        >>> np.testing.assert_allclose(tau, [[3 * 6.6524587321e-25], [0]])
        """
        return self._select("optical_depth")

    @property
    def compton_y(self) -> BinQuery[BinsArray]:
        """Request the projected thermal Sunyaev-Zeldovich Compton y parameter.

        Returns
        -------
        BinQuery
            Select a dimensionless field in grid axis order.

        Notes
        -----
        For physical pixel area A and gas volume V = mass / rho,
        y = sigma_T k_B sum(n_e T V) / (m_e c^2 A). The shared SZ
        calculation also reads the line-of-sight velocity. Empty pixels
        give zero. In an isothermal pixel y scales directly with tau.

        Examples
        --------
        Use a live gas grid with electron density and velocity.
        Set the gas temperature to 1e6 K.

        >>> import numpy as np
        >>> from pynbody import units
        >>> maps = grid.queries.gas_projection()
        >>> y = grid[maps.compton_y]
        >>> factor = units.k.in_units("erg K^-1") * 1e6 / (units.m_e.in_units("g") * units.c.in_units("cm s^-1") ** 2)
        >>> np.testing.assert_allclose(y, np.asarray(grid[maps.optical_depth]) * factor)
        """
        return self._select("compton_y")

    @property
    def ksz_delta_t_over_t(self) -> BinQuery[BinsArray]:
        """Request the fractional temperature shift from the kinetic Sunyaev-Zeldovich effect.

        Returns
        -------
        BinQuery
            Select a dimensionless field in grid axis order.

        Notes
        -----
        Delta T / T = -sigma_T sum(n_e V v_los) / (c A), with gas
        volume V = mass / rho and physical pixel area A. Positive velocity
        along the omitted Cartesian axis gives a decrement. Use velocities
        in the intended frame. The shared SZ calculation also reads gas
        temperature. Empty pixels give zero.

        Examples
        --------
        Use a live x,y gas grid with electron density, temperature and
        uniform positive z velocity of 30 km/s.

        >>> import numpy as np
        >>> from pynbody import units
        >>> maps = grid.queries.gas_projection()
        >>> shift = grid[maps.ksz_delta_t_over_t]
        >>> np.testing.assert_allclose(shift, -np.asarray(grid[maps.optical_depth]) * 30 / units.c.in_units("km s^-1"))
        """
        return self._select("ksz_delta_t_over_t")

    @property
    def xray_luminosity(self) -> BinQuery[BinsArray]:
        """Request the source-frame X-ray luminosity in each projected pixel.

        Returns
        -------
        BinQuery
            Select a field in grid axis order with units of erg s^-1.

        Notes
        -----
        Sum epsilon V over gas particles whose centres fall in the pixel,
        where V = mass / rho. Supply band emissivity epsilon or compute it
        as n_e n_H Lambda from physical number densities and a supplied
        coefficient in erg cm^3 s^-1. Empty pixels give zero.

        Examples
        --------
        Use a live gas grid with one 2 cm^3 particle, n_e = 3 cm^-3,
        n_H = 2 cm^-3 and band coefficient 2 erg cm^3 s^-1.

        >>> import numpy as np
        >>> maps = grid.queries.gas_projection(sz=False, xray_coefficient_field="band")
        >>> power = grid[maps.xray_luminosity]
        >>> np.testing.assert_allclose(power.in_units("erg s^-1"), [[24], [0]])
        """
        return self._select("xray_luminosity")

    @property
    def xray_surface_brightness(self) -> BinQuery[BinsArray]:
        """Request the source-frame X-ray surface brightness of the selected gas.

        Returns
        -------
        BinQuery
            Select a field in grid axis order with units of erg s^-1 cm^-2 sr^-1.

        Notes
        -----
        For isotropic optically thin emission, divide the band luminosity
        sum(epsilon mass / rho) by 4 pi A, with A the physical pixel area
        in cm^2. Empty pixels give zero. Absorption and cosmological
        dimming are excluded.

        Examples
        --------
        Use a live gas grid with one 2 cm^3 particle of emissivity
        12 erg s^-1 cm^-3 in a 2 cm^2 pixel and one empty pixel.

        >>> import numpy as np
        >>> maps = grid.queries.gas_projection(sz=False, emissivity_field="epsilon")
        >>> brightness = grid[maps.xray_surface_brightness]
        >>> intensity = brightness.in_units("erg s^-1 cm^-2 sr^-1")
        >>> np.testing.assert_allclose(intensity, [[3 / np.pi], [0]])
        """
        return self._select("xray_surface_brightness")


@query_factory
def gas_projection(
    *,
    sz: bool = True,
    electron_field: str = "ne",
    temperature_field: str = "temp",
    hydrogen_field: str = "nH",
    xray_coefficient_field: str | None = None,
    emissivity_field: str | None = None,
) -> GasProjectionQueries:
    """Select optically thin SZ and X-ray fields on a gas-only Cartesian grid.

    Parameters
    ----------
    sz : bool, optional
        Enable thermal and kinetic SZ, defaulting to True. Disable for X-ray-only work.
    electron_field : str, optional
        Electron number density field in cm^-3, defaulting to ne.
    temperature_field : str, optional
        Gas temperature field in K, defaulting to temp.
    hydrogen_field : str, optional
        Hydrogen number density field in cm^-3 for the band coefficient, defaulting to nH.
    xray_coefficient_field : str, optional
        Band coefficient in erg cm^3 s^-1. Use this or emissivity_field for X-ray requests.
    emissivity_field : str, optional
        Band volume emissivity in erg s^-1 cm^-3.

    Returns
    -------
    GasProjectionQueries
        Requests for optical depth, SZ signals and source-frame X-ray maps as enabled by the
        settings.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    For optically thin gas on a Cartesian plane, thermal SZ y = sigma_T sum(n_e k_B T V) /
    (m_e c² A), with particle volumes V = mass/rho and pixel area A. This is dimensionless.
    Source-frame X-ray maps require an emissivity or band coefficient field. Select gas
    only. Each whole gas volume contributes to its centre pixel. No ionization, spectral or
    absorption model is assumed.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.gas_projection().compton_y
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    return GasProjectionQueries(
        sz, electron_field, temperature_field, hydrogen_field, xray_coefficient_field, emissivity_field
    )


@dataclass(frozen=True)
class ColumnDensityQueries:
    """Total and per-temperature-phase columns in cm^-2, each in native bin order."""

    pixel_area: ClassVar[str] = "pixel_area"
    count: ClassVar[str] = "count"
    column_density: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum projected species number columns across all temperature phases in inverse square centimetres.",
            "The total column in cm⁻² adds every temperature phase, including any phase at a cut.",
        )
    )
    phase_columns: tuple[BinQuery[BinsArray], ...] = field(
        metadata=column_metadata(
            "Measure the projected species number column contributed by one temperature phase.",
            "The selected column in cm⁻² includes the lower temperature cut and excludes the upper. The "
            "example selects T ≥ 10⁶ K.",
            selector="phase_columns[1]",
        )
    )


@dataclass(frozen=True)
class _Species:
    number_field: str | None
    element_field: str | None
    atomic_mass: float | None
    ion_fraction_field: str | None
    temperature_cuts: tuple[float, ...]
    temperature_field: str

    def __post_init__(self) -> None:
        _maps.validate_columns(self)
        if self.number_field is not None:
            _require_field(self.number_field)
        if self.atomic_mass is not None and self.atomic_mass <= 0:
            raise ValueError("atomic_mass must be positive.")
        temperature_cuts(self.temperature_cuts)


@query_factory
def column_density(
    number_field: str | None = None,
    *,
    element_field: str | None = None,
    atomic_mass: Any = None,
    ion_fraction_field: str | None = None,
    temperature_cuts: Any = (),
    temperature_field: str = "temp",
) -> ColumnDensityQueries:
    """Select a total species map and one scalar map per temperature phase.

    Parameters
    ----------
    number_field : str, optional
        Number density field in cm^-3. Select this or the element mass fraction route.
    element_field : str, optional
        Gas field containing the element mass fraction, used with atomic_mass.
    atomic_mass : float or unit-bearing scalar, optional
        Mass of one atom, in grams for bare inputs.
    ion_fraction_field : str, optional
        Ion fraction multiplying the supplied element abundance.
    temperature_cuts : array_like, optional
        Increasing temperature boundaries, in K for bare values. Ties go to the hotter phase.
    temperature_field : str, optional
        Temperature field for phase assignment, defaulting to temp.

    Returns
    -------
    ColumnDensityQueries
        Total column_density and phase_columns ordered by temperature, all in cm^-2.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    On two Cartesian axes sum species number density times gas volume over the chosen line
    of sight and divide by pixel area for a column in cm^-2. Alternatively supply an element
    mass fraction, atomic mass in grams and optionally an ion fraction. No ionization
    balance is solved.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[0, 1, 2]) @ Bin1D("y", edges=[0, 1, 2])
    >>> key = grid.queries.column_density("nHI").column_density
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    if units.has_units(temperature_cuts):
        temperature_cuts = temperature_cuts.in_units("K")
    if np.ndim(temperature_cuts) != 1:
        raise ValueError("temperature_cuts must be a one-dimensional sequence.")
    cuts = tuple(scalar_in_units(c, "K", "temperature_cuts") for c in temperature_cuts)
    mass = None if atomic_mass is None else scalar_in_units(atomic_mass, "g", "atomic_mass")
    params = asdict(_Species(number_field, element_field, mass, ion_fraction_field, cuts, temperature_field))
    return ColumnDensityQueries(
        _query("column_density", **params),
        tuple(_query("phase_column", **params, phase=i) for i in range(len(cuts) + 1)),
    )


def _field(data: dict[str, Any], name: str, phase: int | None = None) -> ParticleColumn:
    provenance = {key: data[key] for key in ("x_axis", "y_axis", "los_axis")}
    value = data[name] if phase is None else data["phase_columns"][..., phase]
    return ParticleColumn(value, provenance)


def _register_projection(name: str, docs: Column, example: ColumnGroup) -> None:
    @derived(
        name=name,
        ndim=2,
        condition=_projection.cartesian,
        coordinates=_projection.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos", "mass", "rho"),
        hidden=name in _XRAY,
    )
    @example.document(name, docs)
    @particle_kernel
    def projection(
        bins: ParticleInputs,
        *,
        sz: bool = True,
        electron_field: str = "ne",
        temperature_field: str = "temp",
        hydrogen_field: str = "nH",
        xray_coefficient_field: str | None = None,
        emissivity_field: str | None = None,
    ) -> ParticleColumn:
        settings = gas_projection(
            sz=sz,
            electron_field=electron_field,
            temperature_field=temperature_field,
            hydrogen_field=hydrogen_field,
            xray_coefficient_field=xray_coefficient_field,
            emissivity_field=emissivity_field,
        )
        settings._require(name)
        data = bins.queries.group(("gas_projection", settings), lambda: _maps.project_gas(bins.sim, settings, bins))
        return _field(data, name)


def _register_column(name: str) -> None:
    example = ColumnGroup(
        axis="xy",
        factory=column_density,
        arguments='("nH", temperature_cuts=[1e6])',
        result=ColumnDensityQueries,
        sample="sim.gas",
        inputs="gas mass, density rho, number density nH and temperature temp",
        notes="Sum particle counts of the species in each Cartesian pixel and divide by physical area in "
        "cm². A supplied number density n contributes n m/ρ particles per gas element.",
    )

    @derived(
        name=name,
        ndim=2,
        condition=_projection.cartesian,
        coordinates=_projection.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos", "mass"),
        hidden=True,
    )
    @example.document("phase_columns" if name == "phase_column" else name)
    @particle_kernel
    def column(
        bins: ParticleInputs,
        *,
        number_field: str | None = None,
        element_field: str | None = None,
        atomic_mass: float | None = None,
        ion_fraction_field: str | None = None,
        temperature_cuts: tuple[float, ...] = (),
        temperature_field: str = "temp",
        phase: int | None = None,
    ) -> ParticleColumn:
        settings = _Species(
            number_field, element_field, atomic_mass, ion_fraction_field, temperature_cuts, temperature_field
        )
        if (name == "phase_column") != (phase is not None) or (
            phase is not None and (type(phase) is not int or not 0 <= phase <= len(temperature_cuts))
        ):
            raise ValueError("Select one phase per temperature interval.")
        data = bins.queries.group(("column_density", settings), lambda: _maps.project_columns(bins.sim, settings, bins))
        return _field(data, name, phase)


@cache
def register() -> None:
    """Install the gas field recipes once for the live and planned query views."""
    sz = ColumnGroup(
        axis="xy",
        factory=gas_projection,
        sample="sim.gas",
        inputs="gas mass, positive density rho, electron density ne, temperature temp and rest-frame velocities",
        notes="Use optically thin gas on two Cartesian axes. Assign each full gas volume V = m/ρ to the "
        "pixel of its centre. A denotes the physical pixel area.",
    )
    xray = ColumnGroup(
        axis="xy",
        factory=gas_projection,
        arguments='(sz=False, emissivity_field="emission")',
        sample="sim.gas",
        inputs="gas mass, positive density rho and band emissivity emission in erg s⁻¹ cm⁻³",
        notes="Sum gas elements by centre in Cartesian pixels with V = m/ρ. Supply a source-frame band "
        "emissivity ε or a coefficient Λ giving ε = n_e n_H Λ.",
    )
    for name, definition in _SZ.items():
        _register_projection(name, definition, sz)
    for name, definition in _XRAY.items():
        _register_projection(name, definition, xray)
    for name in ("column_density", "phase_column"):
        _register_column(name)

    @derived(
        name="pixel_area",
        ndim=2,
        condition=_projection.cartesian,
        coordinates=_projection.CARTESIAN_PLANES,
        version=1,
        raw=True,
        particles=("pos",),
    )
    @sz.document(
        "pixel_area",
        Column(
            "Return the physical area of each projected gas pixel in square kpc.",
            "A = Δx Δy in kpc² for an xy grid. The returned shape follows bin axis order.",
        ),
    )
    @particle_kernel
    def area(bins: ParticleInputs) -> SimArray:
        return _projection._grid(bins.sim, bins)[0]["pixel_area"]
