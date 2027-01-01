"""Instantaneous flow measurements in the current particle frame."""

from math import fsum
from typing import Any, Literal

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.nodes.sequences import freeze_axis
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.species import check_gas_input
from pynbodyext.extensions.properties._flows import _check_direction, _crossings
from pynbodyext.extensions.properties._gas import resolve_shell_params, shell_axis
from pynbodyext.filters.filt import ValueLike
from pynbodyext.kernels.moments import group_totals
from pynbodyext.util._particle_fields import gas_scalar, particle_field

__all__ = ["PlanarTransport", "RadialMassFlux", "RadialTransport"]


@PropertyBase.dataclass
class RadialMassFlux(PropertyBase[SimArray]):
    """Measure the instantaneous signed mass flow through a spherical shell.

    Parameters
    ----------
    rmin, rmax : float, unit-like or calculator
        Inner (inclusive) and outer (exclusive) radii. Numbers use position
        units. Particles exactly at the origin have no radial direction.
    direction : {"net", "inflow", "outflow"}, default "net"
        Inflow is negative, outflow positive. Net flow sums both contributions.
    vmin : float, unit-like or calculator, default 0
        Minimum absolute radial velocity, inclusive. Numbers use velocity units.
    mass_field : str or GasSpeciesField, default "mass"
        Nonnegative scalar mass per particle, e.g. a metal mass in place of total mass.

    Returns
    -------
    pynbody.array.SimArray
        ``.run(sim).value`` returns scalar rate in Msol/yr, zero when no particles contribute.

    See Also
    --------
    RadialTransport : Separate shells, phases and energy transport.

    Notes
    -----
    The estimator is sum(m * v_radial) / (rmax - rmin), as in Nelson et al.
    (2019, https://arxiv.org/abs/1902.05554). Positions and velocities are
    relative to the current origin and rest frame. Apply centering, periodic
    wrapping and any Hubble flow correction explicitly before measurement.
    The current view must supply finite positions, velocities and masses
    with units that allow conversion to a physical rate.
    Shells use the r field. The velocity projection uses the geometric norm in double precision.

    Examples
    --------
    Use gas flowing strictly outward at 1 kpc in the chosen rest frame.

    >>> from pynbodyext.properties import RadialMassFlux
    >>> rate = RadialMassFlux("0 kpc", "2 kpc", direction="outflow")(gas)
    >>> assert rate.in_units("Msol yr^-1") > 0
    """

    signature_name = "pynbodyext.properties.RadialMassFlux"
    signature_version = 3

    rmin: Param[ValueLike]
    rmax: Param[ValueLike]
    direction: Literal["net", "inflow", "outflow"] = "net"
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel")
    mass_field: Param[str | SimArray] = Param(default="mass")

    def __post_init__(self) -> None:
        _check_direction(self.direction)
        check_gas_input(self.mass_field, "mass")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve both shell limits in the same precision and units as a transport profile."""
        return resolve_shell_params(runtime, super().resolve_params(runtime), ("rmin", "rmax"))

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Divide summed mass times signed radial speed by shell width to obtain the selected flux in Msol/yr."""
        rmin, rmax = float(params.rmin), float(params.rmax)
        if not 0 <= rmin < rmax < np.inf:
            raise ValueError("Shell bounds must be finite and satisfy 0 <= rmin < rmax.")
        flow = _crossings(sim, params, rmin, rmax)
        rate = fsum(flow.mass * flow.normal_speed) / (rmax - rmin)
        return SimArray(rate, flow.rate_units, sim=sim.ancestor).in_units("Msol yr^-1")


def _check_transport(model: Any) -> None:
    _check_direction(model.direction)
    check_gas_input(model.mass_field, "mass")
    check_gas_input(model.temperature_field, "temperature")
    if model.metal_mass_field is not None and model.metal_fraction_field is not None:
        raise ValueError("Specify only one of metal_mass_field and metal_fraction_field.")
    if model.metal_mass_field is not None:
        check_gas_input(model.metal_mass_field, "mass")
    if model.metal_fraction_field is not None:
        if not isinstance(model.mass_field, str):
            raise ValueError("A gas mass fraction requires the total gas mass, not a species mass.")
        check_gas_input(model.metal_fraction_field, "gas_fraction")


@PropertyBase.dataclass
class RadialTransport(PropertyBase[dict[str, SimArray]]):
    """Measure instantaneous transport by spherical shell and temperature phase.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing nonnegative radii in position units or with explicit units.
        Shells include their inner radius and exclude their outer radius.
        The origin is always excluded.
    temperature_cuts : sequence, optional
        Increasing positive temperatures in K or with explicit units. A particle
        on a cut belongs to the hotter phase. Omit cuts for one phase.
    temperature_field : str or GasSpeciesField, default "temp"
        Gas temperature. Only read when cuts are supplied.
    metal_fraction_field, metal_mass_field : str or GasSpeciesField, optional
        Specify one field for metal transport, either a mass fraction in [0, 1]
        or a mass per particle. Omit both to skip the metal measurement.
    direction : {"net", "inflow", "outflow"}, default "net"
        Inflow is negative and outflow positive.
    vmin : float, unit-like or calculator, default 0
        Minimum absolute radial speed, inclusive. Numbers use velocity units.
    mass_field : str or GasSpeciesField, default "mass"
        Nonnegative particle masses. Metal measurements require the same
        total gas mass as the snapshot on each particle.

    Returns
    -------
    dict
        ``.run(sim).value`` returns the physical radial_edges (kpc) and temperature_cuts (K) accompany
        mass_flux and optional metal_mass_flux (Msol/yr) and kinetic_energy_flux
        (erg/s). Rates have shape (shells, phases), with zero for empty cells.

    See Also
    --------
    RadialMassFlux : Return one signed shell rate.

    Notes
    -----
    Each particle transports its mass, metal mass or full kinetic energy
    (m |v|² / 2) times the signed radial velocity divided by the shell width.
    The r field determines membership and double-precision positions define the velocity direction.
    Select the family, center, rest frame and periodic wrapping explicitly.
    A gas model can provide the mass, temperature or gas-normalized metal
    fraction in the same selection. The chosen mass also weights kinetic energy.

    Examples
    --------
    For 10000 K gas flowing outward at 1 kpc, check the cold and hot phases.

    >>> from pynbodyext.properties import RadialTransport
    >>> flow = RadialTransport(["0 kpc", "2 kpc"], temperature_cuts=[1e5])
    >>> out = flow(gas)
    >>> assert out["mass_flux"][0, 0] > 0 and out["mass_flux"][0, 1] == 0
    """

    signature_name = "pynbodyext.properties.RadialTransport"
    signature_version = 4

    radial_edges: Param[Any]
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    metal_fraction_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    metal_mass_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    direction: Literal["net", "inflow", "outflow"] = Param.static(default="net", kw_only=True)
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel", kw_only=True)
    mass_field: Param[str | SimArray] = Param(default="mass", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges", preserve_inline=True, preserve_unit_dtype=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True)
        _check_transport(self)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve the radial transport shell edges in position units and temperature cuts in kelvin."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Measure mass and kinetic energy transport by spherical shell and temperature phase."""
        return _transport(sim, params, planar=False)


@PropertyBase.dataclass
class PlanarTransport(PropertyBase[dict[str, SimArray]]):
    """Measure transport through paired slabs above and below the current xy plane.

    Parameters
    ----------
    height_edges : sequence or calculator
        Increasing nonnegative absolute heights in position units or with units.
    temperature_cuts : sequence, keyword-only, default ()
        Increasing cuts in K. Ties go to the hotter phase.
    temperature_field : str or GasSpeciesField, keyword-only, default temp
        Gas temperature field convertible to K.
    metal_fraction_field : str or GasSpeciesField, keyword-only, optional
        Metal mass fraction field, exclusive with metal_mass_field.
    metal_mass_field : str or GasSpeciesField, keyword-only, optional
        Metal mass per particle.
    direction : {"net", "outflow", "inflow"}, keyword-only, default net
        Choose both signs, positive or negative normal motion.
    vmin : speed or calculator, keyword-only, default 0.0
        Inclusive absolute normal speed cut in velocity units.
    mass_field : str or GasSpeciesField, keyword-only, default mass
        Particle mass field in physical mass units. Metal measurements
        require the same total gas mass as the snapshot on each particle.

    Returns
    -------
    dict
        ``.run(sim).value`` contains mass_flux in Msol/yr and kinetic_energy_flux in
        erg/s by height and phase, plus per-side arrays.

    See Also
    --------
    RadialTransport : Use spherical shells.

    Notes
    -----
    Increasing height_edges define half-open intervals in |z|, in position
    units unless specified. At z=0 there is no outward direction. Outward
    speed is sign(z) times vz. Apply disk alignment, velocity correction and
    any cylindrical aperture to the selection before measuring.

    The same temperature cuts, speed threshold, signed directions and metal
    fields as RadialTransport apply. Each flux is the sum of the transported
    quantity times outward speed divided by slab thickness. Kinetic energy
    includes all velocity components. Rates in Msol/yr or erg/s have shape
    (height, phase). Keys ending in _by_side keep a final axis (-z, +z).

    Examples
    --------
    Use a symmetric vertical wind at heights plus and minus 1 kpc in the disc frame.

    >>> from pynbodyext.properties import PlanarTransport
    >>> import numpy as np
    >>> out = PlanarTransport(["0 kpc", "2 kpc"], direction="outflow")(gas)
    >>> assert np.all(out["mass_flux_by_side"] > 0)
    """

    signature_name = "pynbodyext.properties.PlanarTransport"
    signature_version = 3

    height_edges: Param[Any] = Param(field_name="pos")
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: Param[str | SimArray] = Param(default="temp", kw_only=True)
    metal_fraction_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    metal_mass_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    direction: Literal["net", "inflow", "outflow"] = Param.static(default="net", kw_only=True)
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel", kw_only=True)
    mass_field: Param[str | SimArray] = Param(default="mass", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "height_edges", preserve_inline=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True)
        _check_transport(self)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve slab heights in position units and thermal phase boundaries in kelvin."""
        return resolve_shell_params(runtime, super().resolve_params(runtime), "height_edges")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Measure mass and kinetic energy fluxes by height, temperature phase and side of the disc."""
        return _transport(sim, params, planar=True)


def _transport(sim: SimSnap, params: Any, *, planar: bool) -> dict[str, SimArray]:
    spatial_key = "height_edges" if planar else "radial_edges"
    axis, edges, cuts = shell_axis(params, spatial_key)
    # Check supplied fields before deriving any geometry. An unsplit flow
    # does not need a temperature field.
    temperature = (
        gas_scalar(sim, params.temperature_field, "K", role="temperature_field", readonly=True) if cuts.size else None
    )
    if params.metal_fraction_field is not None or params.metal_mass_field is not None:
        if not isinstance(params.mass_field, str) or params.mass_field != "mass":
            total = particle_field(sim, "mass")
            field = params.mass_field
            other = particle_field(sim, field) if isinstance(field, str) else field
            parent = gas_scalar(sim, total, "Msol", role="mass")
            selected = gas_scalar(sim, other, "Msol", role="mass_field")
            # Each column may have been independently rounded before conversion.
            stored = sum(np.finfo(x.dtype).eps / 2 for x in (total, other) if x.dtype.kind == "f")
            if not np.allclose(selected, parent, rtol=stored + 4 * np.finfo(float).eps, atol=0.0):
                raise ValueError("Metal transport requires total gas mass. Measure a tracer independently.")
    flow = _crossings(sim, params, edges[0], edges[-1], planar=planar)
    shells, _ = axis.assign(flow.coordinates)
    phases = cuts.size + 1
    group = shells * phases
    if temperature is not None:
        group += np.searchsorted(cuts, temperature[flow.rows], side="right")

    shape = (axis.nbins, phases)
    size = axis.nbins * phases
    # Sum both sides directly too. Their individual rounded rates may cancel.
    side = 2 * group + (np.asarray(sim["z"])[flow.rows] > 0) if planar else None
    data = {
        spatial_key: SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc"),
        "temperature_cuts": SimArray(cuts.copy(), "K"),
    }

    def rate(name: str, transported: np.ndarray, source: units.UnitBase, target: str) -> None:
        signed = transported * flow.normal_speed
        rates = group_totals(group, signed, size).reshape(shape) / axis.widths[:, None]
        data[name] = SimArray(rates, source, sim=sim.ancestor).in_units(target)
        if side is not None:
            by_side = group_totals(side, signed, size * 2).reshape(*shape, 2) / axis.widths[:, None, None]
            data[name + "_by_side"] = SimArray(by_side, source, sim=sim.ancestor).in_units(target)

    speed2 = np.einsum("ij,ij->i", flow.velocity, flow.velocity, dtype=float)[flow.rows]
    rate("mass_flux", flow.mass, flow.rate_units, "Msol yr^-1")
    rate("kinetic_energy_flux", 0.5 * speed2 * flow.mass, flow.rate_units * flow.velocity_units**2, "erg s^-1")
    if params.metal_fraction_field is not None:
        fractions = gas_scalar(sim, params.metal_fraction_field, "1", role="metal_fraction_field")
        if np.any(fractions > 1):
            raise ValueError("metal_fraction_field values must be between zero and one.")
        rate("metal_mass_flux", flow.mass * fractions[flow.rows], flow.rate_units, "Msol yr^-1")
    elif params.metal_mass_field is not None:
        mass = sim[params.mass_field] if isinstance(params.mass_field, str) else params.mass_field
        metals = gas_scalar(sim, params.metal_mass_field, mass.units, role="metal_mass_field")
        parent = np.asarray(mass, dtype=float)
        # A unit round trip can move equality by a few ulps. No absolute
        # floor is allowed, including for particles with zero total mass.
        excess = metals > parent
        if np.any(excess & ~np.isclose(metals, parent, rtol=4 * np.finfo(float).eps, atol=0.0)):
            raise ValueError("metal_mass_field cannot exceed the corresponding particle mass.")
        rate("metal_mass_flux", np.minimum(metals, parent)[flow.rows], flow.rate_units, "Msol yr^-1")
    return data
