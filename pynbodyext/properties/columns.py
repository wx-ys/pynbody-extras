"""Element and ion columns and their projected area coverage."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PostprocessorBase, PropertyBase

from ._gas import _boundaries, gas_scalar, gas_volume, resolve_shell_params, temperature_cuts
from .observables import _grid
from .species import check_gas_input

__all__ = ["ColumnDensity", "CoveringFraction", "covering_fraction"]


def _scalar(value: Any, target: str, name: str) -> float:
    if isinstance(value, str):
        value = units.Unit(value)
    if units.has_units(value) or units.is_unit(value):
        value = value.in_units(target)
    raw = np.asarray(value)
    if raw.shape or raw.dtype.kind not in "iuf" or not np.isfinite(raw):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(raw)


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


@PropertyBase.dataclass
class ColumnDensity(PropertyBase[dict[str, Any]]):
    """Integrate a supplied species through the selected gas into Cartesian pixels.

    Provide number_field in inverse volume (field name or GasSpecies.field),
    or element_field (mass fraction)
    and atomic_mass (mass of one atom, e.g. "16 m_p", bare values in g).
    In the latter case an optional ion_fraction_field is a number fraction
    relative to the parent element. No ionization model is evaluated.

    Each particle contributes to the pixel containing its centre. Apply
    depth cuts and frame changes to this property or the enclosing Pipeline.
    The column_density map uses bin order (nx, ny), in cm^-2. phase_columns
    adds a final temperature axis, with ties going into the hotter phase.
    Empty pixels contribute zero. Use an explicit mask for missing coverage.
    """

    signature_name = "pynbodyext.properties.ColumnDensity"

    bins: Param[BinNDResult]
    number_field: Param[str | SimArray] | None = Param(default=None)
    element_field: str | None = Param.static(default=None, kw_only=True)
    atomic_mass: Param[Any] = Param(default=None, target_units="g", kw_only=True)
    ion_fraction_field: str | None = Param.static(default=None, kw_only=True)
    temperature_cuts: Param[Any] = Param(default=(), target_units="K", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)

    def __post_init__(self) -> None:
        if self.number_field is not None:
            check_gas_input(self.number_field, "number")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ColumnDensity or its Pipeline instead of bins.")
        if self.number_field is None:
            if self.element_field is None or self.atomic_mass is None:
                raise ValueError("Supply number_field or both element_field and atomic_mass.")
        elif any(field is not None for field in (self.element_field, self.atomic_mass, self.ion_fraction_field)):
            raise ValueError("number_field cannot be combined with element or ion inputs.")
        for field in (self.element_field, self.ion_fraction_field, self.temperature_field):
            if field is not None and (not isinstance(field, str) or not field.strip()):
                raise ValueError("Column field names must be nonempty strings.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        if len(sim.gas) != len(sim):
            raise ValueError("Select gas before measuring columns.")
        bins = params.bins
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


@PostprocessorBase.dataclass
class CoveringFraction(PostprocessorBase[dict[str, SimArray]]):
    """Apply covering_fraction to a ColumnDensity source in a calculator graph."""

    signature_name = "pynbodyext.properties.CoveringFraction"

    threshold: Any
    radial_edges: Any
    pa_deg: float = 0.0
    half_angle_deg: float = 90.0

    def process(self, value: Mapping[str, Any]) -> dict[str, SimArray]:
        return covering_fraction(
            value, self.threshold, self.radial_edges, pa_deg=self.pa_deg, half_angle_deg=self.half_angle_deg
        )
