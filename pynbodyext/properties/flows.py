"""Instantaneous flow measurements in the current particle frame."""

from typing import Any, Literal, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinAxis, CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.filters.filt import ValueLike

__all__ = ["RadialMassFlux", "RadialTransport"]


def _check_direction(direction: str) -> None:
    if direction not in ("net", "inflow", "outflow"):
        raise ValueError("direction must be 'net', 'inflow' or 'outflow'.")


class _Crossings(NamedTuple):
    rows: np.ndarray
    radii: np.ndarray
    radial_speed: np.ndarray
    mass: np.ndarray
    velocity: np.ndarray
    rate_units: units.UnitBase
    velocity_units: units.UnitBase


def _crossings(sim: SimSnap, params: Any, rmin: float, rmax: float) -> _Crossings:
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

    # Exclude the origin before division. Keep indices into the active view,
    # including repeated particles, to align all transported quantities.
    radius = np.sqrt(np.einsum("ij,ij->i", xyz, xyz, dtype=float))
    rows = np.flatnonzero((radius > 0) & (radius >= rmin) & (radius < rmax))
    vr = np.einsum("ij,ij->i", xyz, velocity, dtype=float)[rows] / radius[rows]
    if params.direction == "inflow":
        keep = vr <= -vmin
    elif params.direction == "outflow":
        keep = vr >= vmin
    else:
        keep = np.abs(vr) >= vmin
    rows = rows[keep]
    return _Crossings(
        rows, radius[rows], vr[keep], weights[rows], velocity, mass.units * vel.units / pos.units, vel.units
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
        Scalar rate in Msol/yr, zero when no particles contribute.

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
    >>> from pynbodyext.filters import FamilyFilter
    >>> flow = RadialMassFlux("9 kpc", "11 kpc", direction="outflow", vmin="50 km s^-1")
    >>> rate = flow.filter(FamilyFilter("gas")).run(sim).value  # doctest: +SKIP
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
        rmin, rmax = float(params.rmin), float(params.rmax)
        if not 0 <= rmin < rmax < np.inf:
            raise ValueError("Shell bounds must be finite and satisfy 0 <= rmin < rmax.")
        flow = _crossings(sim, params, rmin, rmax)
        rate = np.sum(flow.mass * flow.radial_speed) / (rmax - rmin)
        return SimArray(rate, flow.rate_units, sim=sim.ancestor).in_units("Msol yr^-1")


def _boundaries(values: Any, name: str) -> np.ndarray:
    edges = np.atleast_1d(np.asarray(values, dtype=float))
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be a finite, strictly increasing one-dimensional sequence.")
    return edges


def _scalar_field(sim: SimSnap, name: str, role: str, target: Any) -> np.ndarray:
    # Keep lazy file and family access, but don't infer a missing gas field
    # through a temperature or ionization model.
    with sim.lazy_derive_off:
        field = sim[name]
    if field.shape != (len(sim),):
        raise ValueError(f"{role} must contain one value per particle.")
    values = np.asarray(field, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{role} must contain finite nonnegative values.")
    if target == "1" and not units.has_unit(field):
        return values
    return values * field.units.ratio(target, **sim.conversion_context())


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
        The physical radial_edges (kpc) and temperature_cuts (K) accompany
        mass_flux and optional metal_mass_flux (Msol/yr) and kinetic_energy_flux
        (erg/s). Rates have shape (shells, phases), with zero for empty cells.

    Notes
    -----
    Each particle transports its mass, metal mass or full kinetic energy
    (m |v|² / 2) times the signed radial velocity divided by the shell width.
    Select the family, center, rest frame and periodic wrapping explicitly.
    Temperature and metal fields must be in memory or loadable from the
    snapshot. Materialize model-dependent fields before calling this calculator.

    Examples
    --------
    >>> flux = RadialTransport([0, 3, 6], temperature_cuts=[1e5], metal_fraction_field="Z")
    >>> hot = flux(sim.gas)["mass_flux"][:, 1]  # doctest: +SKIP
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
        _check_direction(self.direction)
        if self.metal_mass_field is not None and self.metal_fraction_field is not None:
            raise ValueError("Specify only one of metal_mass_field and metal_fraction_field.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        # A single array is resolved by Param. Lists can mix units and
        # calculator-valued boundaries that need the same evaluation context.
        for name, target in (("radial_edges", runtime.sim["pos"].units), ("temperature_cuts", "K")):
            if isinstance(values[name], (list, tuple)):
                resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
                values[name] = [resolve_value_for(resolver, edge, target_units=target) for edge in values[name]]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray]:
        edges = _boundaries(params.radial_edges, "radial_edges")
        if edges.size < 2 or edges[0] < 0:
            raise ValueError("radial_edges must contain at least two nonnegative radii.")
        cuts = _boundaries(params.temperature_cuts, "temperature_cuts")
        if cuts.size and cuts[0] <= 0:
            raise ValueError("temperature_cuts must be positive.")
        axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
        flow = _crossings(sim, params, edges[0], edges[-1])
        shells, _ = axis.assign(flow.radii)
        phases = cuts.size + 1
        group = shells * phases
        if cuts.size:
            temperature = _scalar_field(sim, params.temperature_field, "temperature_field", "K")
            group += np.searchsorted(cuts, temperature[flow.rows], side="right")

        def rate(transported: np.ndarray, source: units.UnitBase, target: str) -> SimArray:
            totals = np.bincount(group, weights=transported * flow.radial_speed, minlength=axis.nbins * phases)
            rates = totals.reshape(axis.nbins, phases) / axis.widths[:, None]
            return SimArray(rates, source, sim=sim.ancestor).in_units(target)

        speed2 = np.einsum("ij,ij->i", flow.velocity, flow.velocity, dtype=float)[flow.rows]
        data = {
            "radial_edges": SimArray(edges, sim["pos"].units, sim=sim.ancestor).in_units("kpc"),
            "temperature_cuts": SimArray(cuts.copy(), "K"),
            "mass_flux": rate(flow.mass, flow.rate_units, "Msol yr^-1"),
            "kinetic_energy_flux": rate(0.5 * speed2 * flow.mass, flow.rate_units * flow.velocity_units**2, "erg s^-1"),
        }
        if params.metal_fraction_field is not None:
            fractions = _scalar_field(sim, params.metal_fraction_field, "metal_fraction_field", "1")
            if np.any(fractions > 1):
                raise ValueError("metal_fraction_field values must be between zero and one.")
            data["metal_mass_flux"] = rate(flow.mass * fractions[flow.rows], flow.rate_units, "Msol yr^-1")
        elif params.metal_mass_field is not None:
            metals = _scalar_field(sim, params.metal_mass_field, "metal_mass_field", sim[params.mass_field].units)
            data["metal_mass_flux"] = rate(metals[flow.rows], flow.rate_units, "Msol yr^-1")
        return data
