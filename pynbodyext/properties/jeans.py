"""Gas Jeans scales and their resolution in the active particle selection."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PropertyBase

from ._gas import gas_scalar
from .binding import _real_scalar
from .cgm import _ratio
from .dynamics import _geometry, _total

__all__ = ["JeansAnalysis", "jeans_scales"]

_G = units.G.in_units("kpc km^2 s^-2 Msol^-1")
_SPEED = "km s^-1"
_DENSITY = "Msol kpc^-3"


def _values(value: Any, target: str) -> np.ndarray:
    data = np.asarray(value)
    if np.ma.is_masked(value) or data.dtype.kind not in "iuf":
        raise ValueError(f"Supply real, unmasked values in {target}.")
    context = value.conversion_context() if hasattr(value, "conversion_context") else {}
    scale = value.units.ratio(target, **context) if units.has_unit(value) else 1.0
    values = data.astype(float, copy=False) * scale
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Supply finite, nonnegative values in {target}.")
    return values


def jeans_scales(density: Any, sound_speed: Any, *, dispersion: Any = None) -> dict[str, SimArray]:
    """Local Jeans length and mass in physical kpc and solar masses.

    Bare density and sound speed use Msol/kpc³ and km/s. Supply a 3-D RMS
    turbulent speed about the local mean to add isotropic support, with
    squared effective speed c_s² + dispersion² / 3. Density must be positive.
    The Jeans mass is the mass of a uniform sphere of diameter lambda_J.
    Inputs broadcast to a common shape.
    """
    rho = _values(density, _DENSITY)
    if np.any(rho == 0):
        raise ValueError("Density must be positive.")
    speed = _values(sound_speed, _SPEED)
    if dispersion is not None:
        speed = np.hypot(speed, _values(dispersion, _SPEED) / np.sqrt(3.0))
    speed, rho = np.broadcast_arrays(speed, rho)
    length = speed * np.sqrt(np.pi / (_G * rho))
    return {
        "effective_sound_speed": SimArray(speed.copy(), _SPEED),
        "jeans_length": SimArray(length, "kpc"),
        "jeans_mass": SimArray(np.pi / 6 * rho * length**3, "Msol"),
    }


def _resolution(sim: SimSnap, fixed: Any, field: str | None, unit: str, default: np.ndarray) -> np.ndarray:
    if fixed is not None:
        if not _real_scalar(fixed) or not 0 < fixed < np.inf:
            raise ValueError(f"Resolution must be a positive finite scalar in {unit}.")
        return np.full(len(sim), fixed, dtype=float)
    return gas_scalar(sim, field, unit, positive=True) if field else default


def _profile(sim: SimSnap, bins: BinNDResult, mass: np.ndarray, data: dict[str, Any]) -> dict[str, Any]:
    profile = _geometry(sim, bins)
    assigned = bins.model.particle_bin
    if assigned is None:
        raise ValueError("A particle Jeans profile requires bin membership.")
    valid = assigned >= 0
    group, weight = assigned[valid], mass[valid]
    n = bins.nbins
    total = _total(group, weight, n)
    profile["count"] = np.bincount(group, minlength=n)
    profile["mass"] = SimArray(total, "Msol")
    for key in ("jeans_mass", "jeans_length", "mass_ratio", "length_ratio"):
        value = data[key]
        summed = _total(group, weight * np.asarray(value)[valid], n)
        profile[key] = SimArray(_ratio(summed, total), value.units)
    unresolved = _total(group, weight * ~data["resolved"][valid], n)
    profile["unresolved_mass_fraction"] = SimArray(_ratio(unresolved, total), "1")
    return profile


@PropertyBase.dataclass
class JeansAnalysis(PropertyBase[dict[str, Any]]):
    """Resolve the Jeans scale of each gas element and optional radial bins.

    Supply a physical sound speed field, optionally with a 3-D turbulent
    dispersion. Set sound_speed_model to record the input assumption,
    e.g. an effective equation of state for multiphase gas. This label
    does not change the supplied field. The default resolution length is the equal-volume cube
    width (mass/rho)^(1/3). Use length_field="smooth" for smoothing
    length or also length_factor=2 for a kernel extending to twice that
    length. Resolution mass defaults to particle mass. Use mass_field
    for an explicitly supplied kernel mass. Fixed resolution_length
    and resolution_mass use kpc and Msol for bare numbers.

    Both ratios must meet their inclusive minimum (one resolution element
    by default). Zero disables a cut. The global unresolved_mass_fraction
    covers the entire input, even outside bins. An optional Bin1D over
    r or rxy adds a mass-weighted profile with NaN means for empty bins.
    Apply any filter or transformation to the entire measurement.
    """

    signature_name = "pynbodyext.properties.JeansAnalysis"

    bins: Param[Any] = Param(default=None)
    sound_speed_field: str = Param.static(default="cs", kw_only=True)
    sound_speed_model: str = Param.static(default="supplied", kw_only=True)
    dispersion_field: str | None = Param.static(default=None, kw_only=True)
    length_field: str | None = Param.static(default=None, kw_only=True)
    length_factor: float = Param.static(default=1.0, kw_only=True)
    mass_field: str | None = Param.static(default=None, kw_only=True)
    resolution_length: Param[Any] = Param(default=None, target_units="kpc", kw_only=True)
    resolution_mass: Param[Any] = Param(default=None, target_units="Msol", kw_only=True)
    min_length_ratio: float = Param.static(default=1.0, kw_only=True)
    min_mass_ratio: float = Param.static(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.bins, CalculatorBase) and (self.bins.scope.transforms or self.bins.scope.filter is not None):
            raise ValueError("Apply filters and transforms to JeansAnalysis or its Pipeline.")
        if not isinstance(self.sound_speed_model, str) or not self.sound_speed_model.strip():
            raise ValueError("Supply a nonempty sound_speed_model.")
        fields = (self.sound_speed_field, self.dispersion_field, self.length_field, self.mass_field)
        if self.sound_speed_field is None or any(
            x is not None and (not isinstance(x, str) or not x.strip()) for x in fields
        ):
            raise ValueError("Supply nonempty field names.")
        if self.length_field is not None and self.resolution_length is not None:
            raise ValueError("Specify length_field or resolution_length.")
        if self.mass_field is not None and self.resolution_mass is not None:
            raise ValueError("Specify mass_field or resolution_mass.")
        if not _real_scalar(self.length_factor) or not 0 < self.length_factor < np.inf:
            raise ValueError("length_factor must be finite and positive.")
        if self.length_field is None and self.length_factor != 1:
            raise ValueError("length_factor applies only to length_field.")
        for cut in (self.min_length_ratio, self.min_mass_ratio):
            if not _real_scalar(cut) or not 0 <= cut < np.inf:
                raise ValueError("Resolution thresholds must be finite and nonnegative.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring Jeans scales.")
        rho = gas_scalar(sim, "rho", _DENSITY, positive=True)
        mass = gas_scalar(sim, "mass", "Msol", positive=True)
        sound = gas_scalar(sim, params.sound_speed_field, _SPEED)
        sigma = gas_scalar(sim, params.dispersion_field, _SPEED) if params.dispersion_field else None
        result: dict[str, Any] = jeans_scales(rho, sound, dispersion=sigma)
        dx = _resolution(sim, params.resolution_length, params.length_field, "kpc", np.cbrt(mass / rho))
        dx *= params.length_factor
        dm = _resolution(sim, params.resolution_mass, params.mass_field, "Msol", mass)
        length_ratio = np.asarray(result["jeans_length"]) / dx
        mass_ratio = np.asarray(result["jeans_mass"]) / dm
        resolved = (length_ratio >= params.min_length_ratio) & (mass_ratio >= params.min_mass_ratio)
        total = mass.sum()
        result.update(
            assumptions={
                "sound_speed_model": params.sound_speed_model,
                "sound_speed_field": params.sound_speed_field,
                "dispersion_field": params.dispersion_field,
                "length_source": params.length_field
                or ("fixed" if params.resolution_length is not None else "equal_volume"),
                "length_factor": params.length_factor,
                "mass_source": params.mass_field or ("fixed" if params.resolution_mass is not None else "mass"),
                "min_length_ratio": params.min_length_ratio,
                "min_mass_ratio": params.min_mass_ratio,
            },
            resolution_length=SimArray(dx, "kpc"),
            resolution_mass=SimArray(dm, "Msol"),
            length_ratio=SimArray(length_ratio, "1"),
            mass_ratio=SimArray(mass_ratio, "1"),
            resolved=resolved,
            unresolved_mass_fraction=SimArray(mass[~resolved].sum() / total if total else np.nan, "1"),
        )
        if params.bins is not None:
            result["profile"] = _profile(sim, params.bins, mass, result)
        return result
