"""Instantaneous flow measurements in the current particle frame."""

from typing import Any, Literal, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, Pipeline, PostprocessorBase, PropertyBase
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.filters.filt import ValueLike
from pynbodyext.properties._gas import resolve_shell_params, shell_axis
from pynbodyext.util._particle_fields import gas_scalar

__all__ = ["MassLoading", "PlanarTransport", "RadialMassFlux", "RadialTransport"]


def _check_direction(direction: str) -> None:
    if direction not in ("net", "inflow", "outflow"):
        raise ValueError("direction must be 'net', 'inflow' or 'outflow'.")


class _Crossings(NamedTuple):
    rows: np.ndarray
    distances: np.ndarray
    normal_speed: np.ndarray
    mass: np.ndarray
    velocity: np.ndarray
    rate_units: units.UnitBase
    velocity_units: units.UnitBase


def _crossings(sim: SimSnap, params: Any, rmin: float, rmax: float, *, planar: bool = False) -> _Crossings:
    vmin = float(params.vmin)
    if not 0 <= vmin < np.inf:
        raise ValueError("vmin must be finite and nonnegative.")

    pos, vel, mass = sim["pos"], sim["vel"], sim[params.mass_field]
    if mass.shape != (len(sim),):
        raise ValueError("mass_field must contain one mass per particle.")
    xyz, velocity, weights = np.asarray(pos), np.asarray(vel), np.asarray(mass)
    if not all(np.isfinite(field).all() for field in (xyz, velocity, weights)):
        raise ValueError("Positions, velocities and masses must be finite.")
    if np.any(weights < 0):
        raise ValueError("mass_field must contain nonnegative masses.")

    # The centre or midplane has no outward direction. Preserve row order
    # and multiplicity when gathering temperatures and metal abundances.
    if planar:
        distance = np.abs(xyz[:, 2].astype(float))
    else:
        distance = np.sqrt(np.einsum("ij,ij->i", xyz, xyz, dtype=float))
    rows = np.flatnonzero((distance > 0) & (distance >= rmin) & (distance < rmax))
    if planar:
        vr = np.sign(xyz[rows, 2]) * velocity[rows, 2]
    else:
        vr = np.einsum("ij,ij->i", xyz, velocity, dtype=float)[rows] / distance[rows]
    if params.direction == "inflow":
        keep = vr <= -vmin
    elif params.direction == "outflow":
        keep = vr >= vmin
    else:
        keep = np.abs(vr) >= vmin
    rows = rows[keep]
    return _Crossings(
        rows, distance[rows], vr[keep], weights[rows], velocity, mass.units * vel.units / pos.units, vel.units
    )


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
    mass_field : str, default "mass"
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

    Examples
    --------
    Use gas flowing strictly outward at 1 kpc in the chosen rest frame.

    >>> from pynbodyext.properties import RadialMassFlux
    >>> rate = RadialMassFlux("0 kpc", "2 kpc", direction="outflow")(gas)
    >>> assert rate.in_units("Msol yr^-1") > 0
    """

    signature_name = "pynbodyext.properties.RadialMassFlux"

    rmin: Param[ValueLike] = Param(field_name="pos")
    rmax: Param[ValueLike] = Param(field_name="pos")
    direction: Literal["net", "inflow", "outflow"] = "net"
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel")
    mass_field: str = "mass"

    def __post_init__(self) -> None:
        _check_direction(self.direction)

    def calculate(self, sim: SimSnap, params: Any = None) -> SimArray:
        """Divide summed mass times signed radial speed by shell width to obtain the selected flux in Msol/yr."""
        rmin, rmax = float(params.rmin), float(params.rmax)
        if not 0 <= rmin < rmax < np.inf:
            raise ValueError("Shell bounds must be finite and satisfy 0 <= rmin < rmax.")
        flow = _crossings(sim, params, rmin, rmax)
        rate = np.sum(flow.mass * flow.normal_speed) / (rmax - rmin)
        return SimArray(rate, flow.rate_units, sim=sim.ancestor).in_units("Msol yr^-1")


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
    temperature_field : str, default "temp"
        Gas temperature. Only read when cuts are supplied.
    metal_fraction_field, metal_mass_field : str, optional
        Specify one field for metal transport, either a mass fraction in [0, 1]
        or a mass per particle. Omit both to skip the metal measurement.
    direction : {"net", "inflow", "outflow"}, default "net"
        Inflow is negative and outflow positive.
    vmin : float, unit-like or calculator, default 0
        Minimum absolute radial speed, inclusive. Numbers use velocity units.
    mass_field : str, default "mass"
        Nonnegative particle masses.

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
    Select the family, center, rest frame and periodic wrapping explicitly.
    Temperature and metal fields must be in memory or loadable from the
    snapshot. Materialize model-dependent fields before calling this calculator.

    Examples
    --------
    For 10000 K gas flowing outward at 1 kpc, check the cold and hot phases.

    >>> from pynbodyext.properties import RadialTransport
    >>> flow = RadialTransport(["0 kpc", "2 kpc"], temperature_cuts=[1e5])
    >>> out = flow(gas)
    >>> assert out["mass_flux"][0, 0] > 0 and out["mass_flux"][0, 1] == 0
    """

    signature_name = "pynbodyext.properties.RadialTransport"

    radial_edges: Param[Any] = Param(field_name="pos")
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    metal_fraction_field: str | None = Param.static(default=None, kw_only=True)
    metal_mass_field: str | None = Param.static(default=None, kw_only=True)
    direction: Literal["net", "inflow", "outflow"] = Param.static(default="net", kw_only=True)
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel", kw_only=True)
    mass_field: str = Param.static(default="mass", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges", preserve_inline=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True)
        _check_direction(self.direction)
        if self.metal_mass_field is not None and self.metal_fraction_field is not None:
            raise ValueError("Specify only one of metal_mass_field and metal_fraction_field.")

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
    temperature_field : str, keyword-only, default temp
        Gas temperature field convertible to K.
    metal_fraction_field : str, keyword-only, optional
        Metal mass fraction field, exclusive with metal_mass_field.
    metal_mass_field : str, keyword-only, optional
        Metal mass per particle.
    direction : {"net", "outflow", "inflow"}, keyword-only, default net
        Choose both signs, positive or negative normal motion.
    vmin : speed or calculator, keyword-only, default 0.0
        Inclusive absolute normal speed cut in velocity units.
    mass_field : str, keyword-only, default mass
        Particle mass field in physical mass units.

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

    height_edges: Param[Any] = Param(field_name="pos")
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    metal_fraction_field: str | None = Param.static(default=None, kw_only=True)
    metal_mass_field: str | None = Param.static(default=None, kw_only=True)
    direction: Literal["net", "inflow", "outflow"] = Param.static(default="net", kw_only=True)
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel", kw_only=True)
    mass_field: str = Param.static(default="mass", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "height_edges", preserve_inline=True)
        freeze_axis(self, "temperature_cuts", preserve_inline=True)
        _check_direction(self.direction)
        if self.metal_mass_field is not None and self.metal_fraction_field is not None:
            raise ValueError("Specify only one of metal_mass_field and metal_fraction_field.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve slab heights in position units and thermal phase boundaries in kelvin."""
        return resolve_shell_params(runtime, super().resolve_params(runtime), "height_edges")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        """Measure mass and kinetic energy fluxes by height, temperature phase and side of the disc."""
        return _transport(sim, params, planar=True)


def _transport(sim: SimSnap, params: Any, *, planar: bool) -> dict[str, SimArray]:
    spatial_key = "height_edges" if planar else "radial_edges"
    axis, edges, cuts = shell_axis(params, spatial_key)
    flow = _crossings(sim, params, edges[0], edges[-1], planar=planar)
    shells, _ = axis.assign(flow.distances)
    phases = cuts.size + 1
    group = shells * phases
    if cuts.size:
        temperature = gas_scalar(sim, params.temperature_field, "K", role="temperature_field")
        group += np.searchsorted(cuts, temperature[flow.rows], side="right")

    shape = (axis.nbins, phases)
    if planar:
        # Last index enumerates lower (-z) and upper (+z) faces.
        group = 2 * group + (np.asarray(sim["z"])[flow.rows] > 0)
    sides = 2 if planar else 1
    data = {
        spatial_key: SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc"),
        "temperature_cuts": SimArray(cuts.copy(), "K"),
    }

    def rate(name: str, transported: np.ndarray, source: units.UnitBase, target: str) -> None:
        totals = np.bincount(group, weights=transported * flow.normal_speed, minlength=axis.nbins * phases * sides)
        rates = totals.reshape(*shape, sides) / axis.widths[:, None, None]
        converted = SimArray(rates, source, sim=sim.ancestor).in_units(target)
        if planar:
            data[name + "_by_side"] = converted
        data[name] = converted.sum(axis=2)

    speed2 = np.einsum("ij,ij->i", flow.velocity, flow.velocity, dtype=float)[flow.rows]
    rate("mass_flux", flow.mass, flow.rate_units, "Msol yr^-1")
    rate("kinetic_energy_flux", 0.5 * speed2 * flow.mass, flow.rate_units * flow.velocity_units**2, "erg s^-1")
    if params.metal_fraction_field is not None:
        fractions = gas_scalar(sim, params.metal_fraction_field, "1", role="metal_fraction_field")
        if np.any(fractions > 1):
            raise ValueError("metal_fraction_field values must be between zero and one.")
        rate("metal_mass_flux", flow.mass * fractions[flow.rows], flow.rate_units, "Msol yr^-1")
    elif params.metal_mass_field is not None:
        metals = gas_scalar(sim, params.metal_mass_field, sim[params.mass_field].units, role="metal_mass_field")
        rate("metal_mass_flux", metals[flow.rows], flow.rate_units, "Msol yr^-1")
    return data


@PostprocessorBase.dataclass
class MassLoading(PostprocessorBase[dict[str, SimArray]]):
    """Normalize wind rates by a separately measured star formation rate.

    Parameters
    ----------
    source : Pipeline, keyword-only
        Named outflow and sfr calculator outputs as described below.

    Returns
    -------
    dict
        ``.run(sim).value`` retains wind arrays and adds sfr in Msol/yr and
        dimensionless mass_loading by shell or slab and phase.

    See Also
    --------
    StarFormationRate : Provide a recent stellar formation rate.

    Notes
    -----
    Use source=Pipeline({"outflow": wind, "sfr": rate}) with a
    RadialTransport or PlanarTransport set to direction="outflow".
    Supply a finite nonnegative scalar SFR in mass per time. Select gas
    on the wind branch when the rate uses stars. Divide each mass flux
    by the SFR, with no delay. Optional metal flux gives metal_loading
    and outflow_metallicity (metal flux divided by mass flux). Undefined
    ratios are NaN.

    Examples
    --------
    Use outward gas within 2 kpc and stars with massform, tform and a nonzero 100 Myr
    rate.

    >>> from pynbodyext.properties import MassLoading
    >>> from pynbodyext.calculate import Pipeline
    >>> from pynbodyext.filters import FamilyFilter
    >>> from pynbodyext.properties import RadialTransport, StarFormationRate
    >>> wind = RadialTransport([0, 2], direction="outflow").filter(FamilyFilter("gas"))
    >>> source = Pipeline({"outflow": wind, "sfr": StarFormationRate()})
    >>> out = MassLoading(source=source)(sim)
    >>> assert out["mass_loading"][0, 0] > 0
    """

    signature_name = "pynbodyext.properties.MassLoading"

    def __post_init__(self) -> None:
        if not isinstance(self.source, Pipeline) or "sfr" not in self.source.outputs:
            raise ValueError("Use a Pipeline with outflow and sfr outputs.")
        wind = self.source.outputs.get("outflow")
        if not isinstance(wind, (RadialTransport, PlanarTransport)) or wind.direction != "outflow":
            raise ValueError("outflow must use a transport measurement with direction='outflow'.")

    def process(self, value: Any) -> dict[str, SimArray]:
        """Normalize mass flux and any metal flux by the supplied scalar star formation rate."""
        rate = value["sfr"]
        if not isinstance(rate, SimArray) or rate.shape or rate.dtype.kind not in "iuf":
            raise ValueError("sfr must be a real scalar mass rate.")
        try:
            sfr = rate.in_units("Msol yr^-1")
        except units.UnitsException as exc:
            raise ValueError("sfr must have units of mass per time.") from exc
        if not np.isfinite(sfr) or float(sfr) < 0:
            raise ValueError("sfr must be finite and nonnegative.")

        def ratio(numerator: SimArray, denominator: SimArray) -> SimArray:
            den = np.asarray(denominator)
            result = np.full(numerator.shape, np.nan)
            np.divide(np.asarray(numerator), den, out=result, where=den > 0)
            return SimArray(result, "1")

        data = dict(value["outflow"])
        data["sfr"] = sfr
        mass = data["mass_flux"]
        data["mass_loading"] = ratio(mass, sfr)
        if "metal_mass_flux" in data:
            metal = data["metal_mass_flux"]
            data["metal_loading"] = ratio(metal, sfr)
            data["outflow_metallicity"] = ratio(metal, mass)
        return data
