"""Tensor moments from an existing acceleration measurement."""

import hashlib
from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.analysis.virial import VirialResult
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.extensions._shared.magnetism import _GAUSS
from pynbodyext.kernels.surfaces import triangular_surface
from pynbodyext.kernels.virial import ENERGY, PRESSURE, RATE, moment
from pynbodyext.util.arrays import integer_ids

from ._surface_transport import (
    _RHO,
    _SPEED,
    _center,
    _coverage,
    _face_sampler,
    _freeze_fields,
    _magnetic_traction,
    _orientation,
)

__all__ = ["VirialFromTorque", "VirialSurface", "virial_surface"]


@PostprocessorBase.dataclass
class VirialFromTorque(PostprocessorBase[VirialResult]):
    """Reduce tracked gravitational accelerations into a tensor virial budget.

    Parameters
    ----------
    source : calculator
        Produces a TorqueResult with physical velocities and target masses.
        Use GravitationalTorque with id_field to retain velocities.
    ids : sequence of int, optional
        Reduce a component of the shared targets in this ID order. Keep
        all gravity sources. Reject missing or duplicate target IDs.
    frame : {"com", "inertial", "translating", "rotating"}, default "com"
        Observer at the torque chart origin, recentred for com.
    frame_velocity, frame_acceleration : array-like, optional
        Static origin velocity in km/s and acceleration in (km/s)²/kpc.
        Defaults to zero outside com. Translation requires acceleration.
    omega, omega_dot : array-like, optional
        Angular velocity in km/s/kpc and derivative in (km/s/kpc)².
        Only rotating accepts these and requires omega.
    independent_sources : bool, default False
        Confirm fitted fields are disjoint from all other sources.

    Returns
    -------
    VirialResult
        Both calc(sim) and calc.run(sim).value give (3, 3) moments and
        (source, 3, 3) symmetric force moments with physical units.

    See Also
    --------
    VirialResult.from_torque : Apply directly to an archived measurement.
    TensorVirial : Stream a live measurement without saving torque arrays.

    Notes
    -----
    Reuse physical accelerations and levers. Overlapping particle sources
    and absent velocities are errors. A torque vector cannot determine W.
    For a periodic solver the selected receivers must fit one compact
    chart. Solver diagnostics describe the complete parent measurement.

    Examples
    --------
    With a snapshot sim with unique integer iord and the native solver,

    >>> from pynbodyext.properties import GravitationalTorque, VirialFromTorque
    >>> source = GravitationalTorque(id_field="iord", softening=0.1)
    >>> assert VirialFromTorque(source=source)(sim).K.shape == (3, 3)
    """

    signature_name = "pynbodyext.properties.VirialFromTorque"
    signature_version = 2

    ids: Any = Param.static(default=None, kw_only=True)
    frame: str = Param.static(default="com", kw_only=True)
    frame_velocity: Any = Param.static(default=None, kw_only=True)
    frame_acceleration: Any = Param.static(default=None, kw_only=True)
    omega: Any = Param.static(default=None, kw_only=True)
    omega_dot: Any = Param.static(default=None, kw_only=True)
    independent_sources: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        if self.ids is not None:
            self.ids = tuple(map(int, integer_ids(self.ids, "ids", unique=True)))
            record_init_value(self, "ids", self.ids)

    def process(self, value: Any) -> VirialResult:
        """Reconstruct moments from the archived phase space and force columns."""
        return VirialResult.from_torque(
            value,
            ids=self.ids,
            frame=self.frame,
            frame_velocity=self.frame_velocity,
            frame_acceleration=self.frame_acceleration,
            omega=self.omega,
            omega_dot=self.omega_dot,
            independent_sources=self.independent_sources,
        )


def _mesh_id(mesh: Mapping[str, Any]) -> str:
    """Recognize the same physical triangles, including their ordering, across epochs."""
    digest = hashlib.sha256()
    for key, dtype in (("vertices", "<f8"), ("faces", "<i8")):
        values = np.ascontiguousarray(mesh[key], dtype=dtype)
        digest.update(len(values).to_bytes(8, "little"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _inertia_flux(mesh: Mapping[str, Any], r: np.ndarray, weights: np.ndarray, valid: np.ndarray) -> SimArray:
    """Integrate rrᵀ exactly for a face-constant mass flux using barycentric moments."""
    result = moment(r[valid], r[valid], weights)
    xyz, faces = np.asarray(mesh["vertices"]), mesh["faces"][valid]
    centers = np.asarray(mesh["centroids"])[valid]
    for column in faces.T:
        offset = xyz[column] - centers
        result += moment(offset, offset, weights) / 12
    return SimArray(result, RATE)


def virial_surface(
    surface: Mapping[str, Any],
    velocity: Any = None,
    density: Any = None,
    *,
    pressure: Any = None,
    magnetic_field: Any = None,
    center: Any = (0, 0, 0),
    fields: Mapping[str, str] | None = None,
) -> Measurement:
    """Measure signed tensor virial surface terms on a fixed physical mesh.

    Parameters
    ----------
    surface : mapping
        Oriented triangular_surface. Supply outward faces of a fixed region.
    velocity, density : array-like or mapping, optional
        Physical xyz velocities and nonnegative mass densities. Both are
        needed for the momentum term and the outward second moment flux.
    pressure, magnetic_field : array-like or mapping, optional
        Scalar thermal pressure and Gaussian magnetic vector. As for
        velocity and density, use unit-bearing constants, face values or
        Cartesian grids. Grid components are physical xyz in input axes.
    center : array-like, default (0, 0, 0)
        Fixed origin in kpc. Use the same point for the volume terms.
    fields : mapping, optional
        Override grid keys for each input. Defaults are density for
        density and values for all other inputs.

    Returns
    -------
    Measurement
        Signed terms in Msol (km/s)², outward inertia_flux in Msol kpc km/s,
        per-term coverage, missing reasons, mesh identity and enclosed volume.

    See Also
    --------
    GasVirial : Add volume terms.
    SurfaceTransport : Measure scalar and angular momentum fluxes.

    Notes
    -----
    Use face-centre samples and exact geometric moments for each constant
    face flux. Skip unsupported faces without rescaling. Missing pressure
    or magnetic fields leave independent terms available. An open surface
    gives partial integrals. Edge pairing and signed volume cannot certify
    a nonintersecting mesh or the orientation of individual components.

    Examples
    --------
    >>> from pynbody.array import SimArray
    >>> from pynbodyext.properties import triangular_surface, virial_surface
    >>> mesh = triangular_surface([[0, 0, 0], [2, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    >>> s = virial_surface(mesh, pressure=SimArray(2.0, "Pa"))
    >>> assert not s.closed and "pressure_surface" in s.terms
    """
    mesh = triangular_surface(surface["vertices"], surface["faces"])
    area = np.asarray(mesh["face_area"])
    closed, outward = _orientation(mesh, area)
    if closed and not outward:
        raise ValueError("Use outward-oriented faces for a closed virial surface.")
    origin = _center(center)
    r, normals = np.asarray(mesh["centroids"]) - origin, mesh["normals"]
    sample = _face_sampler(
        mesh, {"velocity": velocity, "density": density, "pressure": pressure, "magnetic_field": magnetic_field}, fields
    )
    terms, coverage, missing = Measurement(), Measurement(), Measurement()
    flux = volume = None
    if closed:
        volume = SimArray(np.dot(area, np.einsum("ij,ij->i", r - r[0], normals)) / 3, "kpc^3")
    else:
        missing["boundary"] = "Open, empty or inconsistently oriented mesh."

    def integrate(name: str, traction: np.ndarray) -> np.ndarray:
        valid = np.isfinite(traction).all(axis=1)
        coverage[name] = _coverage(area, valid)
        if valid.any():
            terms[name] = SimArray(moment(r[valid], traction[valid], area[valid]), ENERGY)
        if not len(area) or not valid.all():
            missing[name] = "Incomplete area coverage."
        return valid

    if velocity is not None and density is not None:
        v = sample("velocity", _SPEED, True)
        flow = sample("density", _RHO) * np.einsum("ij,ij->i", v, normals)
        valid = integrate("advection", -flow[:, None] * v)
        if valid.any():
            flux = _inertia_flux(mesh, r, flow[valid] * area[valid], valid)
    else:
        missing["advection"] = "Need both density and velocity on the boundary."
    if pressure is not None:
        integrate("pressure_surface", -sample("pressure", PRESSURE)[:, None] * normals)
    else:
        missing["pressure_surface"] = "No boundary pressure."
    if magnetic_field is not None:
        integrate("magnetic_surface", _magnetic_traction(sample("magnetic_field", _GAUSS, True), normals))
    else:
        missing["magnetic_surface"] = "No boundary magnetic field."
    return Measurement(
        mesh_id=_mesh_id(mesh),
        center=SimArray(origin.copy(), "kpc"),
        closed=closed,
        outward=outward,
        area=mesh["area"],
        volume=volume,
        n_faces=len(area),
        coverage=coverage,
        terms=terms,
        inertia_flux=flux,
        missing=missing,
    )


@PostprocessorBase.dataclass
class VirialSurface(PostprocessorBase[Measurement]):
    """Integrate fixed-volume virial fluxes from a pipeline of fields.

    Parameters
    ----------
    center : array-like, optional
        Fixed physical reference point in kpc, default zero.
    fields : mapping, optional
        Grid field name overrides by input name.
    source : Pipeline
        Supply surface and optional velocity, density, pressure and
        magnetic_field as in virial_surface.

    Returns
    -------
    Measurement
        Both calc(sim) and calc.run(sim).value give signed terms, inertia_flux
        and independent area coverage on the supplied mesh.

    See Also
    --------
    virial_surface : Integrate detached fields and geometry.

    Notes
    -----
    Use a stationary mesh in physical xyz coordinates and absolute velocities.

    Examples
    --------
    With a prepared pipeline of surface inputs,

    >>> from pynbodyext.properties import VirialSurface
    >>> result = VirialSurface(source=inputs)(sim)
    >>> assert result.closed and result.outward
    """

    signature_name = "pynbodyext.properties.VirialSurface"

    center: Any = (0.0, 0.0, 0.0)
    fields: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        self.center = tuple(_center(self.center).tolist())
        record_init_value(self, "center", self.center)
        _freeze_fields(self)

    def process(self, value: Any) -> Measurement:
        """Reduce face-centre fields without carrying a live snapshot."""
        return virial_surface(**value, center=self.center, fields=self.fields)
