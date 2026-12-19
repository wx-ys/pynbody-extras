"""Measurements on observed absorption spectra and samples of sightlines."""

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate import PostprocessorBase

from ._gas import _boundaries
from .events import _number
from .population import _array, _axis

__all__ = ["SightlineAbsorption", "absorption_line", "column_density_distribution", "sightline_absorption"]

_ANGSTROM = "1e-8 cm"
_SPEED = "km s^-1"
_C = units.c.in_units(_SPEED)


def _frame(rest_wavelength: Any, redshift: float) -> tuple[float, float]:
    wave = _number(rest_wavelength, _ANGSTROM, "rest_wavelength")
    stretch = 1.0 + _number(redshift, "1", "redshift")
    if wave <= 0 or stretch <= 0 or not np.isfinite(wave * stretch):
        raise ValueError("Supply a positive rest wavelength and finite positive 1 + z.")
    return wave, stretch


def _channel(values: ArrayLike, name: str, unit: str, edges: np.ndarray) -> np.ndarray:
    data = _array(values, name, unit)
    if len(edges) < 2 or len(data) != len(edges) - 1 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"{name} requires one finite nonnegative value per channel.")
    return data


def _measure(
    edges: np.ndarray, depth: np.ndarray, tau: np.ndarray, rest_widths: np.ndarray, stretch: float, weight: str
) -> dict[str, SimArray]:
    if weight not in ("depth", "optical_depth"):
        raise ValueError("weight must be depth or optical_depth.")
    if weight == "optical_depth" and not np.isfinite(tau).all():
        raise ValueError("Optical-depth weighting of saturated pixels requires a finite optical depth.")
    ew = math.fsum(depth * rest_widths)
    density = tau if weight == "optical_depth" else depth
    active = np.flatnonzero(density > 0)
    velocity = np.full(3, np.nan)
    if active.size:
        # A constant per-channel density gives a linear CDF inside each
        # channel. Drop empty bins to avoid interpolating across gaps.
        areas = (density[active] / density[active].max()) * np.diff(edges)[active]
        cumulative = np.cumsum(areas)
        targets = np.array([0.05, 0.50, 0.95]) * cumulative[-1]
        k = np.searchsorted(cumulative, targets)
        fraction = (targets - np.r_[0.0, cumulative][k]) / areas[k]
        begin = active[k]
        velocity = edges[begin] + np.diff(edges)[begin] * fraction
    return {
        "rest_ew": SimArray(ew, _ANGSTROM),
        "observed_ew": SimArray(ew * stretch, _ANGSTROM),
        "velocity_percentiles": SimArray(velocity, _SPEED),
        "dv90": SimArray(velocity[2] - velocity[0], _SPEED),
        "velocity_edges": SimArray(edges.copy(), _SPEED),
        "optical_depth": SimArray(tau, "1"),
        "normalized_flux": SimArray(np.exp(-tau), "1"),
    }


def absorption_line(
    wavelength_edges: ArrayLike,
    flux: ArrayLike | None = None,
    *,
    rest_wavelength: Any,
    optical_depth: ArrayLike | None = None,
    redshift: float = 0.0,
    weight: Literal["depth", "optical_depth"] = "depth",
) -> dict[str, SimArray]:
    """Integrate a single absorption line with piecewise constant channels.

    Supply observed wavelength edges and the line's rest wavelength in
    Angstrom or length units. Give either continuum-normalized flux in
    [0, 1] or finite nonnegative optical depth. EW uses observed channel
    widths and is divided by 1+z for the rest frame. Velocities use the
    linear optical convention about the redshifted line. The 5th, 50th
    and 95th percentiles use 1-flux or optical depth times channel width.
    Zero absorption gives zero EW and undefined velocity percentiles.
    """
    wave, stretch = _frame(rest_wavelength, redshift)
    edges = _boundaries(_array(wavelength_edges, "wavelength_edges", _ANGSTROM), "wavelength_edges")
    if len(edges) < 2 or edges[0] <= 0 or (flux is None) == (optical_depth is None):
        raise ValueError("Provide positive wavelength edges and exactly one of flux or optical_depth.")
    if flux is not None:
        transmission = _channel(flux, "flux", "1", edges)
        if np.any(transmission > 1):
            raise ValueError("Normalized absorption flux must lie in [0, 1].")
        depth = 1 - transmission
        tau = -np.log(transmission, out=np.full_like(depth, -np.inf), where=transmission > 0)
    else:
        assert optical_depth is not None
        tau = _channel(optical_depth, "optical_depth", "1", edges)
        depth = -np.expm1(-tau)
    center = wave * stretch
    velocity = (edges - center) * (_C / center)
    result = _measure(velocity, depth, tau, np.diff(edges) / stretch, stretch, weight)
    if flux is not None:
        result["normalized_flux"] = SimArray(transmission.copy(), "1")
    return result


def sightline_absorption(
    result: Mapping[str, Any],
    *,
    rest_wavelength: Any,
    integrated_cross_section: Any,
    redshift: float = 0.0,
    weight: Literal["depth", "optical_depth"] = "depth",
) -> dict[str, SimArray]:
    """Convert a Sightline's velocity-resolved column to a binned absorption line.

    The velocity-integrated line cross section is in cm² km/s. Each
    channel's optical depth is its column times this cross section divided
    by its width. Broadening belongs in the upstream column profile. This
    approximation assumes uniform optical depth within each channel and
    includes only the velocities covered by that profile.
    """
    wave, stretch = _frame(rest_wavelength, redshift)
    strength = _number(integrated_cross_section, "cm^2 km s^-1", "integrated_cross_section")
    edges = _boundaries(_array(result["velocity_edges"], "velocity_edges", _SPEED), "velocity_edges")
    column = _channel(result["velocity_column"], "velocity_column", "cm^-2", edges)
    if strength <= 0 or edges[0] <= -_C:
        raise ValueError("Require positive cross section and positive implied wavelengths.")
    widths = np.diff(edges)
    tau = column * strength / widths
    if not np.isfinite(tau).all():
        raise ValueError("Expected a finite channel optical depth.")
    return _measure(edges, -np.expm1(-tau), tau, widths * (wave / _C), stretch, weight)


@PostprocessorBase.dataclass
class SightlineAbsorption(PostprocessorBase[dict[str, SimArray]]):
    """Measure absorption downstream of a Sightline with velocity channels."""

    signature_name = "pynbodyext.properties.SightlineAbsorption"

    rest_wavelength: Any
    integrated_cross_section: Any
    redshift: float = 0.0
    weight: Literal["depth", "optical_depth"] = "depth"

    def process(self, value: Mapping[str, Any]) -> dict[str, SimArray]:
        return sightline_absorption(
            value,
            rest_wavelength=self.rest_wavelength,
            integrated_cross_section=self.integrated_cross_section,
            redshift=self.redshift,
            weight=self.weight,
        )


def column_density_distribution(column: ArrayLike, edges: ArrayLike, *, delta_x: ArrayLike) -> dict[str, Any]:
    """Count one column per representative sightline per absorption path.

    Inputs and bin edges are linear columns in cm^-2. delta_x is the
    dimensionless absorption distance per sightline, scalar or the same
    shape as column. A masked or NaN column removes that sightline's path.
    Measured zeros and columns outside the requested bins retain their
    paths. Bins include the lower and final upper edges. Density is
    counts / (sum(delta_x) * delta_N), undefined without measured paths.
    """
    n = _array(column, "column", "cm^-2", vector=False)
    valid = ~np.isnan(n)
    if np.any(n < 0) or np.any(np.isinf(n)):
        raise ValueError("Use nonnegative finite columns or missing values.")
    distances = _array(delta_x, "delta_x", "1", vector=False)
    if distances.ndim == 0:
        distances = np.broadcast_to(distances, n.shape)
    if distances.shape != n.shape or not np.isfinite(distances[valid]).all() or np.any(distances[valid] <= 0):
        raise ValueError("Provide positive absorption distances per observed column.")
    bounds, axis = _axis(edges, "cm^-2")
    if bounds[0] <= 0:
        raise ValueError("Column density bin edges must be positive.")
    group, inside = axis.assign(n[valid])
    counts = np.bincount(group[inside], minlength=axis.nbins)
    path = math.fsum(distances[valid])
    density = counts / path / np.diff(bounds) if path else np.full(axis.nbins, np.nan)
    return {
        "edges": SimArray(bounds, "cm^-2"),
        "counts": counts,
        "density": SimArray(density, "cm^2"),
        "path": path,
        "observed": int(valid.sum()),
        "missing": int((~valid).sum()),
    }
