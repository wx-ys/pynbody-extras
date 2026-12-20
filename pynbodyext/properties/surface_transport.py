"""Area-weighted statistics and flux budgets on oriented triangular meshes."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase
from pynbodyext.calculate.params.fields import record_init_value

from .fields import _lengths
from .magnetism import _GAUSS
from .surfaces import _face_samples, _signed_flux

__all__ = [
    "SurfaceStatistics",
    "SurfaceIntegral",
    "SurfaceTransport",
    "surface_statistics",
    "surface_integral",
    "surface_transport",
]

_Surface = Mapping[str, Any]
_Budget = dict[str, Any]
_SPEED = "km s^-1"
_RHO = "Msol kpc^-3"
_ENERGY = "km^2 s^-2"


def _coverage(area: np.ndarray, valid: np.ndarray) -> _Budget:
    covered = area[valid].sum()
    return {
        "valid": valid,
        "valid_area": SimArray(covered, "kpc^2"),
        "coverage": float(covered / area.sum()) if len(area) else np.nan,
    }


def _keys(fields: Mapping[str, str] | None, sources: Mapping[str, Any]) -> Mapping[str, str]:
    if fields is None:
        return {}
    if not isinstance(fields, Mapping) or any(
        k not in sources or not isinstance(v, str) or not v.strip() for k, v in fields.items()
    ):
        raise ValueError("Map each supplied input name to a nonempty field name.")
    return fields


def surface_statistics(
    surface: _Surface, data: Mapping[str, Any], *, fields: Mapping[str, str] | None = None
) -> dict[str, _Budget]:
    """Sample named scalar fields and measure their area-weighted moments.

    Each input may be a constant with units, one value per face, or a grid.
    Grid keys default to 'values' and can be specified by input name in fields.
    Missing faces are omitted independently per field. An empty support has
    undefined mean and dispersion. A nonempty mesh without data has NaN integral.
    """
    if not data:
        raise ValueError("Supply at least one scalar field.")
    keys = _keys(fields, data)
    area = np.asarray(surface["face_area"].in_units("kpc^2"))
    result = {}
    for name, source in data.items():
        values = _face_samples(source, keys.get(name, "values"), surface["centroids"], ())
        raw = np.asarray(values)
        valid = np.isfinite(raw)
        weight = area[valid]
        integral = float(np.dot(raw[valid], weight))
        mean = dispersion = np.nan
        if valid.any():
            # Compute deviations from a nearby origin for nearly constant maps.
            diff = raw[valid] - raw[valid][0]
            offset = np.average(diff, weights=weight)
            mean = raw[valid][0] + offset
            dispersion = np.sqrt(np.average((diff - offset) ** 2, weights=weight))
        elif len(area):
            integral = np.nan
        result[name] = {
            **_coverage(area, valid),
            "values": values,
            "mean": SimArray(mean, values.units),
            "dispersion": SimArray(dispersion, values.units),
            "integral": SimArray(integral, values.units * units.kpc**2),
        }
    return result


def _budget(area: np.ndarray, flux: np.ndarray, unit: Any, direction: np.ndarray) -> _Budget:
    valid = np.isfinite(flux)
    if valid.ndim == 2:
        valid = valid.all(axis=1)
    return {**_coverage(area, valid), **_signed_flux(flux, unit, direction, valid)}


def surface_integral(
    surface: _Surface, vector: Any, *, field: str = "values", weight: Any = None, weight_field: str = "values"
) -> _Budget:
    """Integrate an arbitrary oriented vector field at face centroids.

    Return the signed face contributions, net, positive and negative sums,
    finite area and coverage. A supplied scalar multiplier may carry units.
    A vector has physical xyz components regardless of the input grid order.
    """
    centers = surface["centroids"]
    area = np.asarray(surface["face_area"].in_units("kpc^2"))
    values = _face_samples(vector, field, centers, (3,))
    flux = np.einsum("ij,ij->i", np.asarray(values), surface["normals"]) * area
    unit = values.units * units.kpc**2
    if weight is not None:
        factor = _face_samples(weight, weight_field, centers, ())
        flux *= np.asarray(factor)
        unit *= factor.units
    return _budget(area, flux, unit, flux)


def _center(center: Any) -> np.ndarray:
    value = _lengths(center)
    if value.shape != (3,):
        raise ValueError("Supply the angular momentum origin as a three-vector.")
    return value


def surface_transport(
    surface: _Surface,
    velocity: Any,
    density: Any,
    *,
    pressure: Any = None,
    internal_energy: Any = None,
    magnetic_field: Any = None,
    ideal_mhd: bool = False,
    center: Any = (0.0, 0.0, 0.0),
    surface_velocity: Any = None,
    fields: Mapping[str, str] | None = None,
) -> dict[str, _Budget]:
    """Advective rates in the supplied velocity frame, positive along the normal.

    All inputs can be unit-bearing constants, face samples or physical grids.
    Use fields to select grid keys, defaulting to 'density' for mass density
    and 'values' otherwise. The origin for angular momentum is in bare kpc.
    Inflow and outflow for advected quantities use the relative normal speed,
    including for signed angular momentum components. No stress torque is added.

    Give pressure and specific internal energy together for enthalpy advection.
    For moving surfaces, subtract surface_velocity only in the normal crossing
    rate. The result does not include work by the moving boundary.
    A magnetic field in Gaussian cgs units adds signed magnetic flux.
    ideal_mhd=True also computes the ideal Poynting flux in the supplied frame
    on a stationary surface. Use surface_integral for a supplied energy flux.
    """
    if (pressure is None) != (internal_energy is None):
        raise ValueError("Supply both pressure and specific internal energy for enthalpy.")
    if not isinstance(ideal_mhd, bool) or (ideal_mhd and magnetic_field is None):
        raise ValueError("ideal_mhd must be boolean and requires a magnetic field when enabled.")
    if ideal_mhd and surface_velocity is not None:
        raise ValueError("Poynting flux requires a stationary surface.")
    sources = {
        "velocity": velocity,
        "density": density,
        "pressure": pressure,
        "internal_energy": internal_energy,
        "magnetic_field": magnetic_field,
        "surface_velocity": surface_velocity,
    }
    keys = _keys(fields, {k: v for k, v in sources.items() if v is not None})
    centers, normals = surface["centroids"], surface["normals"]
    area = np.asarray(surface["face_area"].in_units("kpc^2"))

    def sample(name: str, unit: str, vector: bool = False) -> np.ndarray:
        field = keys.get(name, "density" if name == "density" else "values")
        source = sources[name]
        if not vector and isinstance(source, Mapping) and np.any(np.asanyarray(source[field]) < 0):
            raise ValueError(f"{name} grid must be nonnegative.")
        values = np.asarray(_face_samples(source, field, centers, (3,) if vector else (), unit))
        if not vector and np.any(values < 0):
            raise ValueError(f"{name} must be nonnegative.")
        return values

    vel = sample("velocity", _SPEED, True)
    rho = sample("density", _RHO)
    crossing = vel if surface_velocity is None else vel - sample("surface_velocity", _SPEED, True)
    vn = np.einsum("ij,ij->i", crossing, normals)
    volume_rate = vn * units.Unit(_SPEED).ratio("kpc yr^-1") * area
    rate = rho * volume_rate
    conversion = units.Unit("Msol yr^-1 km^2 s^-2").ratio("erg s^-1")
    angular = np.cross(np.asarray(centers.in_units("kpc")) - _center(center), vel)
    result = {
        "mass": _budget(area, rate, "Msol yr^-1", vn),
        "kinetic": _budget(area, 0.5 * rate * np.sum(vel**2, axis=1) * conversion, "erg s^-1", vn),
        "angular_momentum": _budget(area, rate[:, None] * angular, "Msol yr^-1 kpc km s^-1", vn),
    }
    if pressure is not None:
        enthalpy_density = rho * sample("internal_energy", _ENERGY) + sample("pressure", _RHO + " " + _ENERGY)
        result["enthalpy"] = _budget(area, enthalpy_density * volume_rate * conversion, "erg s^-1", vn)
    if magnetic_field is not None:
        field = sample("magnetic_field", _GAUSS, True)
        result["magnetic"] = surface_integral(surface, SimArray(field, _GAUSS))
        if ideal_mhd:
            # B x (v x B) / 4pi in Gaussian cgs.
            energy = np.cross(field, np.cross(vel * 1e5, field)) / (4 * np.pi)
            power = surface_integral(surface, SimArray(energy, "erg cm^-2 s^-1"))
            for key in ("face_flux", "outflow", "inflow", "net"):
                power[key] = power[key].in_units("erg s^-1")
            result["poynting"] = power
    return result


def _inputs(value: _Surface) -> dict[str, Any]:
    return {key: data for key, data in value.items() if key != "surface"}


def _freeze_fields(node: Any) -> None:
    if node.fields is not None:
        node.fields = dict(node.fields)
        record_init_value(node, "fields", node.fields)


@PostprocessorBase.dataclass
class SurfaceStatistics(PostprocessorBase[dict[str, _Budget]]):
    """Process a Pipeline with a surface and one or more named scalar maps."""

    signature_name = "pynbodyext.properties.SurfaceStatistics"
    fields: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        _freeze_fields(self)

    def process(self, value: Any) -> dict[str, _Budget]:
        return surface_statistics(value["surface"], _inputs(value), fields=self.fields)


@PostprocessorBase.dataclass
class SurfaceIntegral(PostprocessorBase[_Budget]):
    """Process a Pipeline with surface, vector and optional weight."""

    signature_name = "pynbodyext.properties.SurfaceIntegral"
    field: str = "values"
    weight_field: str = "values"

    def process(self, value: Any) -> _Budget:
        return surface_integral(
            value["surface"],
            value["vector"],
            field=self.field,
            weight=value.get("weight"),
            weight_field=self.weight_field,
        )


@PostprocessorBase.dataclass
class SurfaceTransport(PostprocessorBase[dict[str, _Budget]]):
    """Process surface, velocity, density and optional fields from a Pipeline."""

    signature_name = "pynbodyext.properties.SurfaceTransport"
    center: Any = (0.0, 0.0, 0.0)
    fields: Mapping[str, str] | None = None
    ideal_mhd: bool = False

    def __post_init__(self) -> None:
        self.center = tuple(map(float, _center(self.center)))
        record_init_value(self, "center", self.center)
        _freeze_fields(self)

    def process(self, value: Any) -> dict[str, _Budget]:
        return surface_transport(**value, center=self.center, fields=self.fields, ideal_mhd=self.ideal_mhd)
