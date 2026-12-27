"""Advected quantities and coverage shared by triangular and analytic surfaces."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.kernels.surfaces import _signed_flux
from pynbodyext.util.arrays import lengths_in_kpc as _lengths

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
        raise ValueError("Supply the angular momentum origin as a three-vector.")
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
    crossing = velocity if surface_velocity is None else velocity - surface_velocity
    vn = np.einsum("ij,ij->i", crossing, normals)
    volume_rate = vn * units.Unit(_SPEED).ratio("kpc yr^-1") * area
    rate = density * volume_rate
    carried = velocity if frame_velocity is None else velocity - frame_velocity
    fluxes = {"mass": SimArray(rate, _RATE)}
    if kinetic:
        fluxes["kinetic"] = SimArray(0.5 * rate * np.sum(velocity**2, axis=1) * _POWER, "erg s^-1")
    fluxes["angular_momentum"] = SimArray(rate[:, None] * np.cross(moment_arm, carried), _RATE + " kpc " + _SPEED)
    return vn, volume_rate, fluxes
