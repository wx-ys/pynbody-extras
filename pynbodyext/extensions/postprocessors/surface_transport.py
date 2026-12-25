"""Area-weighted statistics and flux budgets on oriented triangular meshes."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import (
    Param,  # noqa: F401 - generated source annotation
    record_init_value,
)
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.extensions._shared.surfaces import _face_samples, _signed_flux
from pynbodyext.util.arrays import lengths_in_kpc as _lengths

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

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    data : mapping
        Named scalar quantities on faces or Cartesian grids, with units.
    fields : mapping, optional
        Grid field to read for each input name.

    Returns
    -------
    dict
        One record per input, with integral in field units times kpc², mean,
        dispersion, coverage, valid_area and face samples.

    See Also
    --------
    surface_integral : Project a vector onto the oriented normals.

    Notes
    -----
    Each input may be a constant with units, one value per face, or a grid.
    Grid keys default to 'values' and can be specified by input name in fields.
    Missing faces are omitted independently per field. An empty support has
    undefined mean and dispersion. A nonempty mesh without data has NaN integral.

    The area-weighted mean is sum(A f)/sum(A) over supported triangles. The
    dispersion uses the same weights about that mean.

    Examples
    --------
    Use a spatially constant 300 K field and one square kpc of triangular area.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_statistics, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> data = surface_statistics(mesh, {"T": SimArray([300.0], "K")})
    >>> np.testing.assert_allclose(data["T"]["integral"].in_units("K kpc^2"), 300)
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

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    vector : array-like or mapping
        Physical xyz vector at the faces or on a Cartesian grid.
    field : str, default "values"
        Grid vector field.
    weight : array-like or mapping, optional
        Multiplicative scalar field.
    weight_field : str, default "values"
        Grid scalar field.

    Returns
    -------
    dict
        Signed face contributions, net integral and covered area, preserving field
        units times kpc² for the integral.

    See Also
    --------
    surface_flux : Obtain conventional volume or mass flow units.

    Notes
    -----
    Return the signed face contributions, net, positive and negative sums,
    finite area and coverage. A supplied scalar multiplier may carry units.
    A vector has physical xyz components regardless of the input grid order.

    For each triangle evaluate A w (v dot n) with weight w = 1 if omitted.

    Examples
    --------
    The triangle has area 1 kpc² and normal +z. Give each face a vector in km/s.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_integral, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> v = SimArray([[0.0, 0.0, 2.0]], "km s^-1")
    >>> result = surface_integral(mesh, v)
    >>> np.testing.assert_allclose(result["net"].in_units("km s^-1 kpc^2"), 2)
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

    Parameters
    ----------
    surface : mapping
        Oriented mesh from triangular_surface or iso_surface.
    velocity : array-like or mapping
        Physical xyz velocities in km/s.
    density : array-like or mapping
        Mass density in Msol/kpc³.
    pressure : array-like or mapping, optional
        Gas pressure in energy per volume.
    internal_energy : array-like or mapping, optional
        Specific internal energy in squared speed units.
    magnetic_field : array-like or mapping, optional
        Magnetic xyz vectors in gauss.
    surface_velocity : array-like or mapping, optional
        Boundary velocities in km/s, default stationary.
    center : array-like, default (0, 0, 0)
        Angular momentum origin in physical kpc.
    fields : mapping, optional
        Grid key overrides by input name.
    ideal_mhd : bool, default False
        Add ideal Poynting flux for a stationary surface with magnetic field.

    Returns
    -------
    dict
        Mass (Msol/yr), kinetic (erg/s) and angular momentum transport budgets,
        with optional enthalpy, magnetic and Poynting terms.

    See Also
    --------
    surface_flux : Integrate only volume or mass flow.

    Notes
    -----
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

    The mass rate per face is density times area times (v - v_surface) dot n.
    Positive flux follows the oriented normal. Kinetic energy and angular momentum
    use the original frame velocity.

    Examples
    --------
    The triangle has area 1 kpc² and normal +z. Give each face a vector in km/s.

    >>> import numpy as np
    >>> from pynbodyext.properties import surface_transport, triangular_surface
    >>> from pynbody.array import SimArray
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> v = SimArray([[0.0, 0.0, 2.0]], "km s^-1")
    >>> rho = SimArray([3.0], "Msol kpc^-3")
    >>> fixed = surface_transport(mesh, v, rho)
    >>> moving = surface_transport(mesh, v, rho, surface_velocity=v)
    >>> np.testing.assert_allclose(fixed["mass"]["net"].in_units("Msol km s^-1 kpc^-1"), 6)
    >>> np.testing.assert_allclose(moving["mass"]["net"], 0)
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
    """Measure area-weighted scalar statistics over a triangulated surface.

    Parameters
    ----------
    fields : mapping, optional
        Grid field to read per input, default "values".
    source : Pipeline
        Mesh named surface plus one or more named scalar fields.

    Returns
    -------
    dict
        .run(sim).value contains integral, mean, dispersion, coverage and valid
        area per input name.

    See Also
    --------
    surface_statistics : Integrate existing scalar samples over a mesh.

    Notes
    -----
    Sample at triangle centroids. Weight the mean and dispersion by supported face
    area. Check coverage before comparing integrals from different fields.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceStatistics, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)
    >>> src = Pipeline({"surface": mesh, "rho": mass})
    >>> node = SurfaceStatistics(fields={"rho": "density"}, source=src)
    >>> np.testing.assert_allclose(node(layer)["rho"]["mean"], 2)
    """

    signature_name = "pynbodyext.properties.SurfaceStatistics"
    fields: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        _freeze_fields(self)

    def process(self, value: Any) -> dict[str, _Budget]:
        """Compute area-weighted moments and surface integrals for the named scalar fields."""
        return surface_statistics(value["surface"], _inputs(value), fields=self.fields)


@PostprocessorBase.dataclass
class SurfaceIntegral(PostprocessorBase[_Budget]):
    """Integrate a weighted vector field through an oriented mesh.

    Parameters
    ----------
    field : str, default "values"
        Grid key for the xyz vector.
    weight_field : str, default "values"
        Grid key for the optional scalar multiplier.
    source : Pipeline
        Inputs named surface, vector and optionally weight.

    Returns
    -------
    dict
        .run(sim).value contains signed face contributions and net integral in
        vector units times weight units times kpc².

    See Also
    --------
    surface_integral : Integrate supplied vector samples directly.

    Notes
    -----
    The signed sum is the face area times the scalar multiplier and normal vector
    component, summed over supported triangles. Check area coverage before
    interpreting the total.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceIntegral, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"surface": mesh, "vector": speed})
    >>> out = SurfaceIntegral(source=src)(layer)
    >>> np.testing.assert_allclose(out["net"].in_units("km s^-1 kpc^2"), 10)
    """

    signature_name = "pynbodyext.properties.SurfaceIntegral"
    field: str = "values"
    weight_field: str = "values"

    def process(self, value: Any) -> _Budget:
        """Sum oriented vector flux over mesh faces with an optional scalar multiplier."""
        return surface_integral(
            value["surface"],
            value["vector"],
            field=self.field,
            weight=value.get("weight"),
            weight_field=self.weight_field,
        )


@PostprocessorBase.dataclass
class SurfaceTransport(PostprocessorBase[dict[str, _Budget]]):
    """Compute mass, angular momentum and energy transport through a mesh.

    Parameters
    ----------
    center : array-like, default (0, 0, 0)
        Angular momentum origin in physical kpc.
    fields : mapping, optional
        Grid key overrides by input name.
    ideal_mhd : bool, default False
        Add ideal Poynting flux for a stationary surface with magnetic field.
    source : Pipeline
        Inputs named surface, velocity and density. Supply optional pressure and
        internal_energy together, magnetic_field or surface_velocity as needed.

    Returns
    -------
    dict
        .run(sim).value contains mass (Msol/yr), kinetic (erg/s) and angular
        momentum transport budgets, with optional enthalpy, magnetic and Poynting
        terms.

    See Also
    --------
    surface_transport : Evaluate the budgets on detached fields.

    Notes
    -----
    The mass rate per face is density times area times (v - v_surface) dot n.
    Positive flux follows the oriented normal. Kinetic energy and angular momentum
    use the original frame velocity.

    Examples
    --------
    Use box_bins with xyz edges [0, 1, 2] kpc per axis. The snapshot layer has one
    particle at each cell centre, 3 Msol at x = 0.5 and 1 Msol at x = 1.5 kpc. All
    velocities are 10 km/s along +x.

    >>> import numpy as np
    >>> from pynbodyext.properties import SurfaceTransport, ParticleDeposit, IsoSurface
    >>> from pynbodyext.calculate import Pipeline
    >>> mass = ParticleDeposit(box_bins)
    >>> mesh = IsoSurface(2, source=mass)
    >>> speed = ParticleDeposit(box_bins, "vel", weight_field="mass")
    >>> src = Pipeline({"surface": mesh, "velocity": speed, "density": mass})
    >>> out = SurfaceTransport(source=src)(layer)
    >>> np.testing.assert_allclose(out["mass"]["net"].in_units("Msol km s^-1 kpc^-1"), 20)
    """

    signature_name = "pynbodyext.properties.SurfaceTransport"
    center: Any = (0.0, 0.0, 0.0)
    fields: Mapping[str, str] | None = None
    ideal_mhd: bool = False

    def __post_init__(self) -> None:
        self.center = tuple(map(float, _center(self.center)))
        record_init_value(self, "center", self.center)
        _freeze_fields(self)

    def process(self, value: Any) -> dict[str, _Budget]:
        """Evaluate mass, angular momentum and energy budgets through the supplied oriented surface."""
        return surface_transport(**value, center=self.center, fields=self.fields, ideal_mhd=self.ideal_mhd)
