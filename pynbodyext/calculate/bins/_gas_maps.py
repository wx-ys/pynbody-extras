"""Physical projected gas quantities shared by live fields and legacy measurements."""

from __future__ import annotations

from itertools import permutations
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.util.arrays import scalar_in_units as _scalar

from ._radial import gas_scalar
from .model import BinResultModel

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pynbody.snapshot import SimSnap

    from .archive import SavedBins
    from .result import BinNDResult


_THOMSON_CM2 = 6.6524587321e-25  # CODATA 2018
_C_CGS = units.c.in_units("cm s^-1")
_Y_PER_K = units.k.in_units("erg K^-1") / (units.m_e.in_units("g") * _C_CGS**2)


def _band_power(sim: SimSnap, params: Any, volume: np.ndarray, em: np.ndarray | None) -> np.ndarray:
    """Particle luminosities in erg/s for the supplied source-frame band."""
    if params.xray_coefficient_field is not None:
        assert em is not None
        return em * gas_scalar(sim, params.xray_coefficient_field, "erg cm^3 s^-1")
    return volume * gas_scalar(sim, params.emissivity_field, "erg s^-1 cm^-3")


CARTESIAN_PLANES = tuple(permutations(("x", "y", "z"), 2))


def cartesian(bins: Any) -> bool:
    """Match a plane by the two actual coordinates, regardless of display aliases."""
    axes = tuple(bins.axes)
    return (
        len(axes) == 2
        and all(isinstance(axis.prop, str) and axis.prop in ("x", "y", "z") and axis.is_continuous for axis in axes)
        and axes[0].prop != axes[1].prop
    )


def _edges_kpc(sim: SimSnap | None, bins: BinNDResult | SavedBins, index: int) -> np.ndarray:
    axis = bins.axes[index]
    if not axis.is_continuous:
        raise ValueError("Each projection axis must be continuous.")
    if sim is not None and not np.isfinite(np.asarray(sim[axis.prop])).all():
        raise ValueError(f"Positions along the {axis.prop} axis must be finite.")
    source_units = getattr(axis.mins, "units", None)
    if source_units is None or (axis.units is not None and units.Unit(axis.units) != source_units):
        raise ValueError("Projection axis units must match the position field.")
    model = getattr(bins, "model", None)
    if isinstance(model, BinResultModel):
        # Explicit bounds are assigned in the numeric coordinates of the source field.
        spec = model.calculator.axes_specs[index]
        for name in ("edges", "lows", "highs"):
            bounds = getattr(spec, name)
            if units.has_units(bounds) and bounds.units != source_units:
                raise ValueError(f"Explicit {name} must use the position field's current units ({source_units}).")
        context = model.sim.conversion_context()
    else:
        context = getattr(bins, "conversion_context", {})
    return np.asarray(axis.edges, dtype=float) * source_units.ratio("kpc", **context)


def projection_geometry(bins: BinNDResult | SavedBins, *, sim: SimSnap | None = None) -> dict[str, Any]:
    """Reconstruct physical edges and areas on either a live or a saved Cartesian grid."""
    if bins.ndim != 2:
        raise ValueError("bins must define a two-dimensional grid.")
    x, y = (axis.prop for axis in bins.axes)
    axes = ("x", "y", "z")
    if x not in axes or y not in axes or x == y:
        raise ValueError("Projection bins must use two distinct Cartesian axes from x, y and z.")
    x_edges, y_edges = (_edges_kpc(sim, bins, index) for index in (0, 1))
    area = np.outer(np.diff(x_edges), np.diff(y_edges))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Projection bins must have finite, positive physical areas.")
    return {
        "x_axis": x,
        "y_axis": y,
        "los_axis": next(axis for axis in axes if axis not in (x, y)),
        "x_edges": SimArray(x_edges, "kpc"),
        "y_edges": SimArray(y_edges, "kpc"),
        "pixel_area": SimArray(area, "kpc^2"),
    }


def _grid(sim: SimSnap, bins: BinNDResult) -> tuple[dict[str, Any], np.ndarray]:
    if not isinstance(getattr(bins, "model", None), BinResultModel) or bins.ndim != 2:
        raise ValueError("bins must define a two-dimensional grid.")
    group = bins.model.particle_bin
    if bins.sim is not sim or group is None:
        raise ValueError("bins must use the same particle view. Filter the measurement or its Pipeline.")
    return projection_geometry(bins, sim=sim), group


def gas_volume(sim: SimSnap) -> np.ndarray:
    """Physical volumes m/rho in cm³, retaining the active particle order."""
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas particles before measuring gas volumes.")
    mass = gas_scalar(sim, "mass", "g")
    density = gas_scalar(sim, "rho", "g cm^-3", positive=True)
    return mass / density


def _boundaries(values: Any, name: str) -> np.ndarray:
    edges = np.atleast_1d(np.asarray(values, dtype=float))
    if edges.ndim != 1 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError(f"{name} must be a finite, strictly increasing one-dimensional sequence.")
    return edges


def temperature_cuts(values: Any) -> np.ndarray:
    cuts = _boundaries(values, "temperature_cuts")
    if cuts.size and cuts[0] <= 0:
        raise ValueError("temperature_cuts must be positive.")
    return cuts


def _nuclei(sim: SimSnap, params: Any) -> np.ndarray:
    if params.number_field is not None:
        return gas_scalar(sim, params.number_field, "cm^-3") * gas_volume(sim)

    def fraction(field: str) -> np.ndarray:
        values = gas_scalar(sim, field, "1")
        if np.any(values > 1):
            raise ValueError(f"{field} must be a fraction in [0, 1].")
        return values

    mass = _scalar(params.atomic_mass, "g", "atomic_mass")
    if mass <= 0:
        raise ValueError("atomic_mass must be positive.")
    count = gas_scalar(sim, "mass", "g") * fraction(params.element_field) / mass
    if params.ion_fraction_field is not None:
        count *= fraction(params.ion_fraction_field)
    return count


def validate_columns(params: Any) -> None:
    if params.number_field is None:
        if params.element_field is None or params.atomic_mass is None:
            raise ValueError("Supply number_field or both element_field and atomic_mass.")
    elif any(field is not None for field in (params.element_field, params.atomic_mass, params.ion_fraction_field)):
        raise ValueError("number_field cannot be combined with element or ion inputs.")
    for field in (params.element_field, params.ion_fraction_field, params.temperature_field):
        if field is not None and (not isinstance(field, str) or not field.strip()):
            raise ValueError("Column field names must be nonempty strings.")


def validate_projection(params: Any) -> None:
    if not isinstance(params.sz, bool):
        raise ValueError("sz must be a boolean.")
    if params.xray_coefficient_field is not None and params.emissivity_field is not None:
        raise ValueError("Specify only one of xray_coefficient_field and emissivity_field.")
    if not params.sz and params.xray_coefficient_field is None and params.emissivity_field is None:
        raise ValueError("Enable SZ or supply an X-ray field.")
    fields = [params.temperature_field]
    fields.extend(f for f in (params.xray_coefficient_field, params.emissivity_field) if f is not None)
    if any(not isinstance(f, str) or not f.strip() for f in fields):
        raise ValueError("Gas field names must be nonempty strings.")


def project_columns(sim: SimSnap, params: Any, bins: BinNDResult) -> dict[str, Any]:
    if len(sim.gas) != len(sim):
        raise ValueError("Select gas before measuring columns.")
    data, pixels = _grid(sim, bins)
    inside = pixels >= 0
    particles = _nuclei(sim, params)
    cuts = temperature_cuts(params.temperature_cuts)
    phases = cuts.size + 1
    group = pixels[inside] * phases
    if cuts.size:
        temp = gas_scalar(sim, params.temperature_field, "K")
        group += np.searchsorted(cuts, temp[inside], side="right")
    totals = np.bincount(group, weights=particles[inside], minlength=bins.nbins * phases)
    area = np.asarray(data["pixel_area"].in_units("cm^2"))
    columns = totals.reshape(*area.shape, phases) / area[..., None]
    if not np.isfinite(columns).all():
        raise ValueError("Column densities must be finite.")
    data["temperature_cuts"] = SimArray(cuts, "K")
    data["count"] = np.bincount(pixels[inside], minlength=bins.nbins).reshape(area.shape)
    data["column_density"] = SimArray(columns.sum(axis=-1), "cm^-2")
    data["phase_columns"] = SimArray(columns, "cm^-2")
    return data


def project_gas(sim: SimSnap, params: Any, bins: BinNDResult) -> dict[str, Any]:
    result, group = _grid(sim, bins)
    inside = group >= 0
    pixels = group[inside]
    result["count"] = np.bincount(pixels, minlength=bins.nbins).reshape(bins.shape_bins)
    area = np.asarray(result["pixel_area"].in_units("cm^2"))
    volume = gas_volume(sim)

    def total(values: np.ndarray) -> np.ndarray:
        summed = np.bincount(pixels, weights=values[inside], minlength=bins.nbins)
        if not np.isfinite(summed).all():
            raise ValueError("Projected totals must be finite.")
        return summed.reshape(bins.shape_bins).astype(float, copy=False)

    if params.sz or params.xray_coefficient_field is not None:
        electrons = gas_scalar(sim, params.electron_field, "cm^-3") * volume
    if params.sz:
        temperature = gas_scalar(sim, params.temperature_field, "K")
        velocity = gas_scalar(sim, "v" + result["los_axis"], "cm s^-1", signed=True)
        cross_section = _THOMSON_CM2 * electrons
        result["optical_depth"] = SimArray(total(cross_section) / area, "1")
        result["compton_y"] = SimArray(total(cross_section * temperature) * _Y_PER_K / area, "1")
        result["ksz_delta_t_over_t"] = SimArray(-total(cross_section * velocity) / _C_CGS / area, "1")
    if params.xray_coefficient_field is None and params.emissivity_field is None:
        return result
    em = None
    if params.xray_coefficient_field is not None:
        em = electrons * gas_scalar(sim, params.hydrogen_field, "cm^-3")
    luminosity = total(_band_power(sim, params, volume, em))
    result["xray_luminosity"] = SimArray(luminosity, "erg s^-1")
    result["xray_surface_brightness"] = SimArray(luminosity / (4 * np.pi * area), "erg s^-1 cm^-2 sr^-1")
    return result


def coverage_settings(
    threshold: Any, radial_edges: Any, pa_deg: float, half_angle_deg: float
) -> tuple[float, np.ndarray]:
    cut = _scalar(threshold, "cm^-2", "threshold")
    if units.has_units(radial_edges):
        radial_edges = radial_edges.in_units("kpc")
    if np.ndim(radial_edges) != 1:
        raise ValueError("radial_edges must be one-dimensional.")
    edges = _boundaries([_scalar(edge, "kpc", "radius") for edge in radial_edges], "radial_edges")
    if cut < 0 or len(edges) < 2 or edges[0] < 0:
        raise ValueError("Use a nonnegative threshold and at least two nonnegative radial_edges.")
    if not np.isfinite(pa_deg) or not 0 < half_angle_deg <= 90:
        raise ValueError("Use finite pa_deg and 0 < half_angle_deg <= 90.")
    return cut, edges


def covering_fraction(
    result: Mapping[str, Any],
    threshold: Any,
    radial_edges: Any,
    *,
    mask: np.ndarray | None = None,
    pa_deg: float = 0.0,
    half_angle_deg: float = 90.0,
) -> dict[str, SimArray]:
    """Measure the fraction of valid projected area at or above a column threshold.

    Numeric thresholds use cm^-2, radii kpc. Pixel centres assign whole
    pixels to half-open annuli about the origin. True entries in mask
    select observed pixels in bin order, including measured zeros. A
    finite half-angle below 90 selects opposing sectors around pa_deg,
    measured from the first axis towards the second. The central pixel
    at exactly zero radius has no azimuth and is omitted for sectors.
    Annuli with no valid area have undefined coverage.
    """
    cut, edges = coverage_settings(threshold, radial_edges, pa_deg, half_angle_deg)
    x, y = (np.asarray(result[key].in_units("kpc")) for key in ("x_edges", "y_edges"))
    dx = ((x[1:] + x[:-1]) / 2)[:, None]
    dy = (y[1:] + y[:-1]) / 2
    radius = np.hypot(dx, dy)
    column = np.asarray(result["column_density"].in_units("cm^-2"))
    area = np.asarray(result["pixel_area"].in_units("kpc^2"))
    if column.shape != radius.shape or area.shape != radius.shape or not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Column geometry requires matching maps with positive finite pixel areas.")
    valid = np.isfinite(column)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != column.shape or mask.dtype.kind != "b":
            raise ValueError("mask must be boolean with the same shape as the column map.")
        valid &= mask
    if half_angle_deg < 90:
        angle = np.degrees(np.arctan2(dy, dx))
        valid &= (radius > 0) & (np.abs((angle - pa_deg + 90) % 180 - 90) <= half_angle_deg)
    index = np.searchsorted(edges, radius, side="right") - 1
    valid &= (index >= 0) & (index < len(edges) - 1)

    def areas(keep: np.ndarray) -> np.ndarray:
        return np.bincount(index[keep], weights=area[keep], minlength=len(edges) - 1).astype(float, copy=False)

    total = areas(valid)
    covered = areas(valid & (column >= cut))
    fraction = np.divide(covered, total, out=np.full_like(total, np.nan), where=total > 0)
    return {
        "radial_edges": SimArray(edges, "kpc"),
        "threshold": SimArray(cut, "cm^-2"),
        "valid_area": SimArray(total, "kpc^2"),
        "covered_area": SimArray(covered, "kpc^2"),
        "covering_fraction": SimArray(fraction, "1"),
    }
