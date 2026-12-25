"""Galaxy neighbours, centre separations and the gas around a moving target."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions._shared.environment import _density_from_positions, _positive, _validate_neighbours
from pynbodyext.extensions._shared.neighbourhood import minimum_image
from pynbodyext.util._particle_fields import gas_scalar

__all__ = ["NeighbourDensity", "CenterOffset", "SatelliteEnvironment"]


def _vector(value: Any, name: str) -> np.ndarray:
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite three-vector.")
    return v


@PropertyBase.dataclass
class NeighbourDensity(PropertyBase[dict[str, Any]]):
    """Apply neighbour_density to the current selection of tracer positions.

    Parameters
    ----------
    k : int
        Positive rank of the neighbour, default five.
    box_size : scalar or calculator, optional
        Periodic side in kpc. Omit for open boundaries.
    mean_density : scalar or calculator, optional
        Reference number density per cubic or square kpc.
    projection : str, optional
        Drop x, y or z for a projected surface density.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value return distance in kpc, number_density, mean_density and
        dimensionless overdensity per tracer.

    See Also
    --------
    neighbour_density : Use aligned positions directly or reuse ranked distances.

    Notes
    -----
    Each selected position contributes one tracer regardless of mass. At kth distance r, divide
    k by 4 pi r^3 / 3 or by pi r^2 in projection. Zero r and insufficient neighbours give NaN
    densities.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import NeighbourDensity
    >>> env = NeighbourDensity(k=1)(gas)
    >>> assert list(env["distance"]) == [1, 1]
    """

    signature_name = "pynbodyext.properties.NeighbourDensity"

    k: int = 5
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    mean_density: Param[Any] = Param(default=None, kw_only=True)
    projection: str | None = Param.static(default=None, kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Estimate tracer density and overdensity from the distance to each tracer's kth neighbour."""
        _validate_neighbours(params.k, params.projection)
        return _density_from_positions(
            sim["pos"],
            params.k,
            box_size=params.box_size,
            mean_density=params.mean_density,
            projection=params.projection,
        )


@PropertyBase.dataclass
class CenterOffset(PropertyBase[dict[str, Any]]):
    """Offset from the potential minimum (or supplied kpc point) to peak gas density.

    Parameters
    ----------
    reference : vector or calculator, optional
        Reference position in kpc. Omit to use the selected minimum of stored phi.
    scale : scalar or calculator, optional
        Positive normalizing length in kpc.
    box_size : scalar or calculator, optional
        Periodic cubic side length in kpc.
    density_field : str
        Gas density field convertible to g/cm^3, default rho.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value return center, peak, offset and distance in kpc and
        optionally normalized_distance. Without gas the peak and offset are NaN.

    See Also
    --------
    SatelliteEnvironment : Sample ambient gas at a chosen position.

    Notes
    -----
    Subtract the reference from the position of maximum gas density and take the norm after
    applying any minimum-image correction.

    Ties use the first particle in selection order. The optional scale
    normalizes the Euclidean separation. All bare lengths are physical kpc.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import CenterOffset
    >>> result = CenterOffset(reference=(1., 0., 0.), scale=2.)(gas)
    >>> assert float(result["normalized_distance"]) == 0.5
    """

    signature_name = "pynbodyext.properties.CenterOffset"

    reference: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    scale: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    density_field: str = Param.static(default="rho", kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure the separation between the gas density peak and the supplied centre or potential minimum."""
        center = peak = np.full(3, np.nan)
        if params.reference is not None:
            center = _vector(params.reference, "reference")
        elif len(sim):
            with sim.lazy_derive_off:
                phi = np.asarray(sim["phi"])
            if phi.shape != (len(sim),) or not np.isfinite(phi).all():
                raise ValueError("phi must contain finite scalar potentials.")
            center = _vector(sim["pos"][np.argmin(phi)].in_units("kpc"), "potential minimum")
        gas = sim.gas
        if len(gas):
            rho = gas_scalar(gas, params.density_field, "g cm^-3")
            peak = _vector(gas["pos"][np.argmax(rho)].in_units("kpc"), "density peak")
        delta = minimum_image(peak - center, params.box_size)
        distance = np.linalg.norm(delta)
        result = {
            "center": SimArray(center, "kpc"),
            "peak": SimArray(peak, "kpc"),
            "offset": SimArray(delta, "kpc"),
            "distance": SimArray(distance, "kpc"),
        }
        if params.scale is not None:
            result["normalized_distance"] = SimArray(distance / _positive(params.scale, "scale"), "1")
        return result


_AMBIENT = {
    "density": "g cm^-3",
    "temperature": "K",
    "gas_velocity": "km s^-1",
    "relative_velocity": "km s^-1",
    "relative_speed": "km s^-1",
    "ram_pressure": "dyn cm^-2",
}


@PropertyBase.dataclass
class SatelliteEnvironment(PropertyBase[dict[str, Any]]):
    """Sample gas in [inner_radius, radius) around one moving object.

    Parameters
    ----------
    radius : scalar or calculator
        Exclusive outer radius in physical kpc.
    inner_radius : scalar or calculator
        Inclusive inner radius in kpc, default zero.
    position : vector or calculator
        Target xyz position in kpc, default origin.
    velocity : vector or calculator
        Target xyz velocity in km/s, default zero.
    box_size : scalar or calculator, optional
        Periodic box length in kpc.
    restoring_pressure : scalar or calculator, optional
        Positive pressure in dyn/cm^2 for a stripping ratio.
    temperature_field : str
        Gas temperature column in convertible units, default temp.

    Returns
    -------
    dict
        calc(sim) and calc.run(sim).value give count, density, temperature, velocities and
        ram_pressure in dyn/cm^2. Empty or zero-mass samples have undefined gas properties.

    See Also
    --------
    stripping_pressure : Supply an approximate restoring pressure.

    Notes
    -----
    Supply gas pos, vel, mass, positive rho and temperature. Estimate rho_eff = sum(m) /
    sum(m/rho) and P_ram = rho_eff * |velocity - gas_velocity|^2 in cgs.

    Supply a common frame in physical kpc and km/s or convertible units.
    Select host gas, excluding bound satellite material as appropriate.
    Density is mass over occupied particle volume, temperature and bulk
    velocity are mass weighted. Relative velocity is target minus gas.
    The optional restoring pressure is in dyn/cm². A ratio above one is
    a stripping criterion, not a mass-loss rate.

    Examples
    --------
    Use a gas snapshot named gas with two particles on the x axis at
    0 and 1 kpc. Their masses are 1 and 2 Msol, temperatures 10000 K,
    densities equal, x velocities +3 and -3 km/s and IDs consecutive.

    >>> from pynbodyext.properties import SatelliteEnvironment
    >>> sample = SatelliteEnvironment(2.)(gas)
    >>> assert sample["count"] == 2 and float(sample["gas_velocity"][0]) == -1
    """

    signature_name = "pynbodyext.properties.SatelliteEnvironment"

    radius: Param[Any] = Param(target_units="kpc")
    inner_radius: Param[Any] = Param(default=0.0, target_units="kpc", kw_only=True)
    position: Param[Any] = Param(default=(0.0, 0.0, 0.0), target_units="kpc", kw_only=True)
    velocity: Param[Any] = Param(default=(0.0, 0.0, 0.0), target_units="km s^-1", kw_only=True)
    box_size: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    restoring_pressure: Param[Any] = Param(default=None, target_units="dyn cm^-2", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure local gas density, relative motion and ram pressure around the moving satellite."""
        outer = _positive(params.radius, "radius")
        inner = params.inner_radius
        if np.ndim(inner) or not 0 <= inner < outer:
            raise ValueError("Require 0 <= inner_radius < radius.")
        position = _vector(params.position, "position")
        velocity = _vector(params.velocity, "velocity")
        gas = sim.gas
        delta = minimum_image(np.asarray(gas["pos"].in_units("kpc"), dtype=float) - position, params.box_size)
        if not np.isfinite(delta).all():
            raise ValueError("Gas positions must be finite.")
        distance = np.linalg.norm(delta, axis=1)
        local = gas[(distance >= inner) & (distance < outer)]
        density = temperature = np.nan
        bulk = np.full(3, np.nan)
        if len(local):
            mass = gas_scalar(local, "mass", "g")
            if mass.sum() > 0:
                density = mass.sum() / (mass / gas_scalar(local, "rho", "g cm^-3", positive=True)).sum()
                temperature = np.average(gas_scalar(local, params.temperature_field, "K"), weights=mass)
                velocities = np.asarray(local["vel"].in_units("km s^-1"), dtype=float)
                if not np.isfinite(velocities).all():
                    raise ValueError("Gas velocities must be finite.")
                bulk = np.average(velocities, axis=0, weights=mass)
        relative = velocity - bulk
        speed = np.linalg.norm(relative)
        ram = density * (speed * 1e5) ** 2
        values = (density, temperature, bulk, relative, speed, ram)
        result: dict[str, Any] = {
            name: SimArray(v, unit) for (name, unit), v in zip(_AMBIENT.items(), values, strict=True)
        }
        result["count"] = len(local)
        if params.restoring_pressure is not None:
            pressure = _positive(params.restoring_pressure, "restoring_pressure")
            result["stripping_ratio"] = SimArray(ram / pressure, "1")
        return result
