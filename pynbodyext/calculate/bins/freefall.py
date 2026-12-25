"""Spherical gravitating mass and free-fall diagnostics at particles or shell midpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util._particle_fields import _ratio, gas_scalar
from pynbodyext.util.arrays import increasing_edges as _boundaries

from ._groups import register_columns, requests
from ._measurements._radial import _enclosed, _radial_groups, shell_radii
from .arrays import BinsArray  # noqa: TC001 - public result annotations
from .axes import BinAxis
from .extensions import BinQuery  # noqa: TC001 - public result annotations

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from .result import BinNDResult


_G = units.G.in_units("kpc^3 Msol^-1 Gyr^-2")


def _radii_and_mass(sim: SimSnap, *, shells: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if not len(sim):
        return np.empty(0), np.empty(0)
    if shells:
        return shell_radii(sim), gas_scalar(sim, "mass", "Msol")
    xyz = np.asarray(sim["pos"], dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Particle positions must be finite.")
    return np.linalg.norm(xyz, axis=1), gas_scalar(sim, "mass", "Msol")


def _cooling(sim: SimSnap, params: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per-particle cooling times in Gyr and the mask contributing to their mean."""
    time = params.cooling_time_field
    if time is not None:
        # Only GasSpecies encodes nonpositive losses as missing times.
        # Stored fields must still supply one finite value per gas particle.
        keep = np.ones(len(sim), dtype=bool)
        if isinstance(time, SimArray):
            keep = ~np.isnan(np.asarray(time))
            time = time.copy()
            time[~keep] = 0.0
        return gas_scalar(sim, time, "Gyr"), keep
    loss = gas_scalar(sim, params.cooling_rate_field, "erg g^-1 Gyr^-1", signed=True)
    thermal = gas_scalar(sim, params.thermal_field, "erg g^-1")
    cooling = loss > 0
    return np.divide(thermal, loss, out=np.zeros_like(thermal), where=cooling), cooling


def _times(radius: np.ndarray, mass: np.ndarray, local: bool) -> np.ndarray:
    coefficient = 2.0 if local else np.pi**2 / 8.0
    result = np.sqrt(_ratio(coefficient * radius**3, _G * mass))
    result[radius == 0] = np.nan
    return result


def _shell_cooling(
    axis: BinAxis,
    radii: np.ndarray,
    mass: np.ndarray,
    time: np.ndarray,
    fall: np.ndarray,
    midpoint: np.ndarray,
    membership: np.ndarray | None,
) -> dict[str, np.ndarray]:
    group, inside = axis.assign(radii) if membership is None else (membership, membership >= 0)

    def total(value: np.ndarray) -> np.ndarray:
        return np.bincount(group[inside], weights=value[inside], minlength=axis.nbins).astype(float, copy=False)

    cooling = np.isfinite(time)
    paired = cooling & np.isfinite(fall)
    cooling_mass = total(mass * cooling)
    paired_mass = total(mass * paired)
    mean_time = _ratio(total(mass * np.where(cooling, time, 0)), cooling_mass)
    ratios = _ratio(time, fall)
    return {
        "cooling_mass_fraction": _ratio(cooling_mass, total(mass)),
        "cooling_time": SimArray(mean_time, "Gyr"),
        "cooling_to_free_fall": _ratio(mean_time, midpoint),
        "paired_mass": SimArray(paired_mass, "Msol"),
        "mean_cooling_to_free_fall": _ratio(total(mass * np.where(paired, ratios, 0)), paired_mass),
        "ratio_of_means": _ratio(total(mass * np.where(paired, time, 0)), total(mass * np.where(paired, fall, 0))),
    }


def evaluate(sim: SimSnap, params: Any, edges: Any, *, membership: np.ndarray | None = None) -> dict[str, Any]:
    """Measure gravity from all selected particles and cooling from gas only."""
    radii, mass = _radii_and_mass(sim, shells=edges is not None)
    scale = sim["pos"].units.ratio("kpc", **sim.conversion_context())
    local = params.definition == "local"
    axis = None
    limits = radii
    result: dict[str, Any] = {}
    if edges is not None:
        edges = _boundaries(edges, "radial_edges")
        if edges.size < 2 or edges[0] < 0:
            raise ValueError("radial_edges must contain at least two nonnegative radii.")
        axis = BinAxis("r", "r", edges[:-1], edges[1:], include_rightmost=False)
        limits = (edges[:-1] + edges[1:]) / 2
        result["radial_edges"] = SimArray(edges * scale, "kpc")

    def enclosed(r: np.ndarray) -> np.ndarray:
        # Advancing the upper bound by exactly one representable step
        # admits ties without swallowing a distinct neighbouring radius.
        upper = np.nextafter(r, np.inf) if params.boundary == "inclusive" else r
        return _enclosed(radii, mass, upper)

    masses = enclosed(limits)
    fall = _times(limits * scale, masses, local)
    result.update(
        radius=SimArray(limits * scale, "kpc"),
        enclosed_mass=SimArray(masses, "Msol"),
        free_fall_time=SimArray(fall, "Gyr"),
    )
    if params.cooling_time_field is not None or params.cooling_rate_field is not None:
        gas = sim.gas
        rows = gas.get_index_list(sim)
        time = np.full(len(sim), np.nan)
        if len(gas):
            cooling, keep = _cooling(gas, params)
            time[rows[keep]] = cooling[keep]
        if axis is None:
            result["cooling_time"] = SimArray(time, "Gyr")
            result["cooling_to_free_fall"] = _ratio(time, fall)
        else:
            gas_r = radii[rows]
            particle_fall = _times(gas_r * scale, enclosed(gas_r), local)
            result.update(
                _shell_cooling(
                    axis,
                    gas_r,
                    mass[rows],
                    time[rows],
                    particle_fall,
                    fall,
                    None if membership is None else membership[rows],
                )
            )
    return result


def validate(boundary: str, definition: str) -> None:
    if boundary not in ("strict", "inclusive") or definition not in ("mean_density", "local"):
        raise ValueError("Invalid free-fall definition or enclosed mass boundary.")


@dataclass(frozen=True, kw_only=True)
class _Options:
    boundary: Literal["strict", "inclusive"] = "strict"
    definition: Literal["mean_density", "local"] = "mean_density"
    cooling_time_field: str | None = None
    cooling_rate_field: str | None = None
    thermal_field: str = "u"

    def __post_init__(self) -> None:
        validate(self.boundary, self.definition)
        if self.cooling_time_field is not None and self.cooling_rate_field is not None:
            raise ValueError("Specify only one of cooling_time_field and cooling_rate_field.")
        for name in (self.thermal_field, self.cooling_time_field, self.cooling_rate_field):
            if name is not None and (not isinstance(name, str) or not name.strip()):
                raise ValueError("Cooling and thermal inputs must be nonempty field names.")
        if self.thermal_field is None:
            raise ValueError("Specify a thermal field.")


@dataclass(frozen=True)
class FreeFallQueries:
    """Gravity at shell midpoints and matched cooling measurements on gas."""

    radius: BinQuery[BinsArray]
    enclosed_mass: BinQuery[BinsArray]
    free_fall_time: BinQuery[BinsArray]
    cooling_mass_fraction: BinQuery[BinsArray]
    cooling_time: BinQuery[BinsArray]
    cooling_to_free_fall: BinQuery[BinsArray]
    paired_mass: BinQuery[BinsArray]
    mean_cooling_to_free_fall: BinQuery[BinsArray]
    ratio_of_means: BinQuery[BinsArray]


_NAMES = {key: "free_fall_" + key for key in FreeFallQueries.__annotations__}
_NAMES["free_fall_time"] = "free_fall_time"


def free_fall(
    *,
    boundary: Literal["strict", "inclusive"] = "strict",
    definition: Literal["mean_density", "local"] = "mean_density",
    cooling_time_field: str | None = None,
    cooling_rate_field: str | None = None,
    thermal_field: str = "u",
) -> FreeFallQueries:
    """Select spherical fields on continuous r shells with include_rightmost=False.

    Gravity uses every selected family, including mass below the first shell.
    At the arithmetic midpoint r, strict uses M(<r) and inclusive M(<=r).
    The mean-density and local squared times are pi² r³/(8 GM) and 2 r³/(GM).
    For cooling supply a gas time or a specific energy-loss rate. The mean of
    ratios and ratio of means both restrict to gas with two defined times.
    """
    options = _Options(
        boundary=boundary,
        definition=definition,
        cooling_time_field=cooling_time_field,
        cooling_rate_field=cooling_rate_field,
        thermal_field=thermal_field,
    )
    return requests(FreeFallQueries, _NAMES, options)


def _shells(grid: BinNDResult) -> bool:
    axis = grid.axes[0]
    return axis.is_continuous and not axis.include_rightmost


def shell_geometry(grid: BinNDResult) -> tuple[np.ndarray, np.ndarray]:
    """Return the half-open spherical boundaries in position units and shared membership."""
    sim = grid.sim
    membership = _radial_groups(sim, grid)
    axis = grid.axes[0]
    length = getattr(axis.mins, "units", None)
    if length is None or (axis.units is not None and units.Unit(axis.units) != length):
        raise ValueError("Bin units must match the radial field.")
    factor = length.ratio(sim["pos"].units, **sim.conversion_context())
    edges = np.asarray(axis.edges, dtype=float) * factor
    if edges[0] < 0 or not np.isfinite(edges).all():
        raise ValueError("Spherical shells require finite nonnegative radii.")
    return edges, membership


def _measure(grid: BinNDResult, params: _Options) -> dict[str, Any]:
    edges, membership = shell_geometry(grid)
    return evaluate(grid.sim, params, edges, membership=membership)


def register() -> None:
    register_columns(
        _NAMES,
        _Options,
        _measure,
        version=1,
        ndim=1,
        axis=("r",),
        condition=_shells,
        particles=("pos", "mass"),
        hidden=tuple(key for key in _NAMES if key not in ("free_fall_time", "radius", "enclosed_mass")),
    )
