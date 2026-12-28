"""Free-fall and cooling calculations shared by shell measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.bins.axes import BinAxis
from pynbodyext.kernels.radial import _enclosed
from pynbodyext.util._particle_fields import _ratio, gas_scalar, shell_radii
from pynbodyext.util.arrays import increasing_edges as _boundaries

from ._radial import _radial_groups

if TYPE_CHECKING:
    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs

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
        # Gas models mask net heating and unresolved EOS cooling times.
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


def _shells(grid: ParticleInputs) -> bool:
    axis = grid.axes[0]
    return axis.is_continuous and not axis.include_rightmost


def shell_geometry(grid: ParticleInputs) -> tuple[np.ndarray, np.ndarray]:
    """Return the half-open spherical boundaries in position units and shared membership."""
    sim = grid.sim
    membership = _radial_groups(sim, grid)
    axis = grid.axes[0]
    length = getattr(axis.mins, "units", None)
    if length is None or (axis.units is not None and units.Unit(axis.units) != length):
        raise ValueError("Bin units must match the radial field.")
    # Even ratio(u, u) can differ from unity by one ULP for a scaled unit.
    # Preserve exact midpoint ties when coordinates already use this unit.
    edges = np.asarray(axis.edges, dtype=float)
    target = sim["pos"].units
    if length != target:
        edges = edges * length.ratio(target, **sim.conversion_context())
    if edges[0] < 0 or not np.isfinite(edges).all():
        raise ValueError("Spherical shells require finite nonnegative radii.")
    return edges, membership
