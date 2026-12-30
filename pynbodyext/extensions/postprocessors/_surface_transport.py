"""Advected quantities and coverage shared by triangular and analytic surfaces."""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.params.fields import record_init_value
from pynbodyext.extensions._shared.parameters import _field_keys
from pynbodyext.kernels.surfaces import _signed_flux, face_samples
from pynbodyext.kernels.virial import MAGNETIC_PRESSURE
from pynbodyext.util.arrays import lengths_in_kpc as _lengths

_Surface = Mapping[str, Any]
_Budget = dict[str, Any]
_SPEED = "km s^-1"
_RHO = "Msol kpc^-3"
_RATE = "Msol yr^-1"
_POWER = units.Unit(_RATE + " km^2 s^-2").ratio("erg s^-1")


def _coverage(area: np.ndarray, valid: np.ndarray) -> _Budget:
    if area.ndim == 1:
        covered = area[valid].sum()
        coverage = float(covered / area.sum()) if len(area) else np.nan
    else:
        covered = np.where(valid, area, 0.0).sum(axis=1)
        total = area.sum(axis=1)
        coverage = np.divide(covered, total, out=np.full(len(area), np.nan), where=total > 0)
    return {"valid": valid, "valid_area": SimArray(covered, "kpc^2"), "coverage": coverage}


def _budget(area: np.ndarray, flux: np.ndarray, unit: Any, direction: np.ndarray) -> _Budget:
    valid = np.isfinite(flux)
    if valid.ndim > direction.ndim:
        valid = valid.all(axis=-1)
    return {**_coverage(area, valid), **_signed_flux(flux, unit, direction, valid)}


def _center(center: Any) -> np.ndarray:
    value = _lengths(center)
    if value.shape != (3,):
        raise ValueError("Supply the origin as a three-vector.")
    return value


def _advective_fluxes(
    moment_arm: np.ndarray,
    normals: np.ndarray,
    area: np.ndarray,
    velocity: np.ndarray,
    density: np.ndarray,
    surface_velocity: np.ndarray | None,
    *,
    frame_velocity: np.ndarray | None = None,
    kinetic: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, SimArray]]:
    """Use surface motion for crossing and frame motion for carried angular momentum only."""
    vn = np.einsum("ij,ij->i", velocity if surface_velocity is None else velocity - surface_velocity, normals)
    volume_rate = vn * units.Unit(_SPEED).ratio("kpc yr^-1") * area
    rate = density * volume_rate
    angular = np.cross(moment_arm, velocity if frame_velocity is None else velocity - frame_velocity)
    fluxes = {"mass": SimArray(rate, _RATE)}
    if kinetic:
        fluxes["kinetic"] = SimArray(0.5 * rate * np.sum(velocity**2, axis=1) * _POWER, "erg s^-1")
    fluxes["angular_momentum"] = SimArray(rate[:, None] * angular, _RATE + " kpc " + _SPEED)
    return vn, volume_rate, fluxes


def _face_sampler(
    surface: _Surface, sources: Mapping[str, Any], fields: Mapping[str, str] | None
) -> Callable[..., np.ndarray]:
    keys = _field_keys(fields, {k: v for k, v in sources.items() if v is not None})

    def sample(name: str, unit: str, vector: bool = False) -> np.ndarray:
        field = keys.get(name, "density" if name == "density" else "values")
        source = sources[name]
        if not vector and isinstance(source, Mapping) and np.any(np.asanyarray(source[field]) < 0):
            raise ValueError(f"{name} grid must be nonnegative.")
        values = np.asarray(face_samples(source, field, surface["centroids"], (3,) if vector else (), unit))
        if not vector and np.any(values < 0):
            raise ValueError(f"{name} must be nonnegative.")
        return values

    return sample


def _orientation(surface: _Surface, area: np.ndarray) -> tuple[bool, bool]:
    """Check directed edge pairing and the sign of the summed oriented volume."""
    faces = np.asarray(surface["faces"])
    if not len(faces):
        return False, False
    edges = np.stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()), axis=1)
    ordered = edges[np.lexsort((edges[:, 1], edges[:, 0]))]
    reverse = edges[np.lexsort((edges[:, 0], edges[:, 1])), ::-1]
    if not np.array_equal(ordered, reverse) or np.any(np.all(ordered[1:] == ordered[:-1], axis=1)):
        return False, False
    centers = np.asarray(surface["centroids"].in_units("kpc"))
    volumes = np.einsum("ij,ij->i", centers - centers[0], surface["normals"]) * area
    return True, bool(volumes.sum() > 0)


def _freeze_fields(node: Any) -> None:
    if node.fields is not None:
        node.fields = dict(node.fields)
        record_init_value(node, "fields", node.fields)


def _magnetic_traction(b: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Maxwell traction in Msol (km/s)²/kpc³ for B in Gaussian cgs units."""
    bn = np.einsum("ij,ij->i", b, normals)
    b2 = np.einsum("ij,ij->i", b, b)
    return (b * bn[:, None] - 0.5 * b2[:, None] * normals) * MAGNETIC_PRESSURE
