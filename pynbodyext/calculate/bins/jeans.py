"""Per-particle Jeans scales and mass-weighted radial measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import _ratio, _real_scalar, gas_scalar
from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._groups import register_columns, requests
from ._measurements._dynamics import _geometry, _total
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .extensions import BinQuery  # noqa: TC001 - public result annotations

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult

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

    Parameters
    ----------
    density : array-like
        Positive finite gas density, bare values in Msol/kpc³.
    sound_speed : array-like
        Nonnegative finite thermal sound speed in km/s.
    dispersion : array-like, optional
        Nonnegative finite three-dimensional RMS random speed in km/s.

    Returns
    -------
    dict of SimArray
        Broadcast effective_sound_speed (km/s), jeans_length (kpc) and jeans_mass (Msol).

    See Also
    --------
    JeansAnalysis : Compare these scales with particle or cell resolution.

    Notes
    -----
    For uniform density rho, c_eff² = c_s² + dispersion²/3,
    lambda_J = c_eff sqrt(pi/(G rho)) and M_J = pi rho lambda_J³/6.
    The isotropic dispersion term assumes unresolved support. A coherent
    bulk flow should be removed before estimating dispersion.

    Examples
    --------
    >>> import numpy as np
    >>> from pynbodyext.properties import jeans_scales
    >>> j = jeans_scales([1e6, 4e6], 10)
    >>> np.testing.assert_allclose(j["jeans_mass"][0], 2*j["jeans_mass"][1])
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


def validate(params: Any) -> None:
    if not isinstance(params.sound_speed_model, str) or not params.sound_speed_model.strip():
        raise ValueError("Supply a nonempty sound_speed_model.")
    fields = (params.sound_speed_field, params.dispersion_field, params.length_field, params.mass_field)
    if params.sound_speed_field is None or any(
        x is not None and (not isinstance(x, str) or not x.strip()) for x in fields
    ):
        raise ValueError("Supply nonempty field names.")
    if params.length_field is not None and params.resolution_length is not None:
        raise ValueError("Specify length_field or resolution_length.")
    if params.mass_field is not None and params.resolution_mass is not None:
        raise ValueError("Specify mass_field or resolution_mass.")
    if not _real_scalar(params.length_factor) or not 0 < params.length_factor < np.inf:
        raise ValueError("length_factor must be finite and positive.")
    if params.length_field is None and params.length_factor != 1:
        raise ValueError("length_factor applies only to length_field.")
    for cut in (params.min_length_ratio, params.min_mass_ratio):
        if not _real_scalar(cut) or not 0 <= cut < np.inf:
            raise ValueError("Resolution thresholds must be finite and nonnegative.")


def evaluate(sim: SimSnap, bins: BinNDResult | None, params: Any) -> dict[str, Any]:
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
    if bins is not None:
        result["profile"] = _profile(sim, bins, mass, result)
    return result


@dataclass(frozen=True, kw_only=True)
class _Options:
    sound_speed_field: str = "cs"
    sound_speed_model: str = "supplied"
    dispersion_field: str | None = None
    length_field: str | None = None
    length_factor: float = 1.0
    mass_field: str | None = None
    resolution_length: float | None = None
    resolution_mass: float | None = None
    min_length_ratio: float = 1.0
    min_mass_ratio: float = 1.0

    def __post_init__(self) -> None:
        validate(self)


@dataclass(frozen=True)
class JeansQueries:
    """Gas resolution profiles on r or rxy."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    jeans_length: BinQuery[BinsArray]
    jeans_mass: BinQuery[BinsArray]
    length_ratio: BinQuery[BinsArray]
    mass_ratio: BinQuery[BinsArray]
    unresolved_mass_fraction: BinQuery[BinsArray]


_NAMES = {
    "count": "jeans_count",
    "mass": "jeans_gas_mass",
    "jeans_length": "jeans_length",
    "jeans_mass": "jeans_mass",
    "length_ratio": "jeans_length_ratio",
    "mass_ratio": "jeans_mass_ratio",
    "unresolved_mass_fraction": "jeans_unresolved_mass_fraction",
}


def jeans(
    *,
    sound_speed_field: str = "cs",
    sound_speed_model: str = "supplied",
    dispersion_field: str | None = None,
    length_field: str | None = None,
    length_factor: float = 1.0,
    mass_field: str | None = None,
    resolution_length: float | str | None = None,
    resolution_mass: float | str | None = None,
    min_length_ratio: float = 1.0,
    min_mass_ratio: float = 1.0,
) -> JeansQueries:
    """Measure Jeans scales for each gas element before mass-weighting in shells."""
    params = _Options(
        sound_speed_field=sound_speed_field,
        sound_speed_model=sound_speed_model,
        dispersion_field=dispersion_field,
        length_field=length_field,
        length_factor=length_factor,
        mass_field=mass_field,
        resolution_length=None if resolution_length is None else _scalar(resolution_length, "kpc", "resolution_length"),
        resolution_mass=None if resolution_mass is None else _scalar(resolution_mass, "Msol", "resolution_mass"),
        min_length_ratio=min_length_ratio,
        min_mass_ratio=min_mass_ratio,
    )
    return requests(JeansQueries, _NAMES, params)


def _measure(grid: BinNDResult, params: _Options) -> dict[str, Any]:
    return evaluate(grid.sim, grid, params)["profile"]


def register() -> None:
    register_columns(_NAMES, _Options, _measure, version=1, ndim=1, axis=("r", "rxy"), particles=("mass", "rho"))
