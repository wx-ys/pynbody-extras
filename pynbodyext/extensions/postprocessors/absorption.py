"""Measurements on observed absorption spectra and samples of sightlines."""

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.kernels.catalogue import column_values, edge_values, quantity_value
from pynbodyext.kernels.catalogue_groups import sample_axis
from pynbodyext.kernels.spectra import absorption_percentiles
from pynbodyext.util.arrays import array_unit_source, quantity_scale, storage_roundoff

__all__ = ["SightlineAbsorption", "absorption_line", "column_density_distribution", "sightline_absorption"]

_ANGSTROM = "1e-8 cm"
_SPEED = "km s^-1"
_C = units.c.in_units(_SPEED)


def _frame(rest_wavelength: Any, redshift: float) -> tuple[float, float]:
    wave = quantity_value(rest_wavelength, _ANGSTROM, "rest_wavelength")
    stretch = 1.0 + quantity_value(redshift, "1", "redshift")
    if wave <= 0 or stretch <= 0 or not np.isfinite(wave * stretch):
        raise ValueError("Supply a positive rest wavelength and finite positive 1 + z.")
    return wave, stretch


def _channel(values: ArrayLike, name: str, unit: str, edges: np.ndarray) -> np.ndarray:
    data = column_values(values, name, unit)
    if len(edges) < 2 or len(data) != len(edges) - 1 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"{name} requires one finite nonnegative value per channel.")
    return data


def _edge_precision(values: Any, unit: str) -> float:
    """Budget the source rounding and a round trip between physical units."""
    source = array_unit_source(values)
    precision = storage_roundoff(source)
    if units.has_unit(source) and quantity_scale(source, unit) != 1.0:
        precision += np.finfo(float).eps
    return precision


def _measure(
    edges: np.ndarray,
    depth: np.ndarray,
    tau: np.ndarray,
    coordinate: np.ndarray,
    *,
    rest_scale: float,
    stretch: float,
    weight: str,
    edge_precision: float,
    column: np.ndarray | None = None,
) -> dict[str, SimArray]:
    if weight not in ("depth", "optical_depth"):
        raise ValueError("weight must be depth or optical_depth.")
    if weight == "optical_depth" and not np.isfinite(tau).all():
        raise ValueError("Optical-depth weighting of saturated pixels requires a finite optical depth.")
    ew = math.fsum(depth * (np.diff(coordinate) * rest_scale))
    if weight == "optical_depth" and column is not None:
        # The common integrated cross section cancels in the normalized CDF.
        velocity = absorption_percentiles(edges, column)
    else:
        density = tau if weight == "optical_depth" else depth
        velocity = absorption_percentiles(edges, density, coordinate=coordinate, edge_precision=edge_precision)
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

    Parameters
    ----------
    wavelength_edges : array-like
        Increasing positive observed wavelength boundaries in Angstrom.
    flux : array-like, optional
        Continuum-normalized transmission per bin.
    rest_wavelength : length
        Transition wavelength in the source frame, bare in Angstrom.
    optical_depth : array-like, optional
        Finite optical depths in place of flux.
    redshift : float, default 0
        Source redshift relative to the observer.
    weight : {"depth", "optical_depth"}
        Use the continuum deficit or optical depth for velocity percentiles.

    Returns
    -------
    dict
        Rest and observed equivalent widths (Angstrom), velocity_percentiles and
        dv90 (km/s), and channel transmission and depth.

    See Also
    --------
    sightline_absorption : Start from a velocity-resolved species column.

    Notes
    -----
    Supply observed wavelength edges and the line's rest wavelength in
    Angstrom or length units. Give either continuum-normalized flux in
    [0, 1] or finite nonnegative optical depth. EW uses observed channel
    widths and is divided by 1+z for the rest frame. Velocities use the
    linear optical convention about the redshifted line. The 5th, 50th
    and 95th percentiles use 1-flux or optical depth times channel width.
    A plateau uses the first edge reaching the target, accounting for
    coordinate storage and conversion at a gap. Zero absorption gives
    zero EW and undefined velocity percentiles.

    Examples
    --------
    Half transmission over two observed Angstrom at redshift one gives half an
    Angstrom in the rest frame.

    >>> import numpy as np
    >>> from pynbodyext.properties import absorption_line
    >>> line = absorption_line([1999, 2001], [0.5], rest_wavelength=1000, redshift=1)
    >>> np.testing.assert_allclose(line["rest_ew"], 0.5)
    """
    wave, stretch = _frame(rest_wavelength, redshift)
    edges = edge_values(wavelength_edges, "wavelength_edges", _ANGSTROM)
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
    result = _measure(
        velocity,
        depth,
        tau,
        edges,
        rest_scale=1 / stretch,
        stretch=stretch,
        weight=weight,
        edge_precision=_edge_precision(wavelength_edges, _ANGSTROM),
    )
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

    Parameters
    ----------
    result : mapping
        Velocity edges in km/s and columns in cm^-2 per channel.
    rest_wavelength : length
        Transition wavelength in the source frame, bare in Angstrom.
    integrated_cross_section : quantity
        Line strength integrated over velocity, in cm² km/s.
    redshift : float, default 0
        Source redshift relative to the observer.
    weight : {"depth", "optical_depth"}
        Use the continuum deficit or optical depth for velocity percentiles.

    Returns
    -------
    dict
        Channel optical_depth and normalized_flux, rest and observed equivalent
        widths in angstrom, velocity percentiles and dv90 in km/s.

    See Also
    --------
    voigt_spectrum : Construct profiles from individual absorbing components.

    Notes
    -----
    The velocity-integrated line cross section is in cm² km/s. Each
    channel's optical depth is its column times this cross section divided
    by its width. Optical-depth percentiles use the integrated columns
    directly. At a gap the earliest crossing is retained. Broadening
    belongs in the upstream column profile. This
    approximation assumes uniform optical depth within each channel and
    includes only the velocities covered by that profile.

    Examples
    --------
    A unit optical depth over one channel transmits a fraction exp(-1).

    >>> import numpy as np
    >>> from pynbodyext.properties import sightline_absorption
    >>> ray = dict(velocity_edges=[-5, 5], velocity_column=[1e14])
    >>> out = sightline_absorption(ray, rest_wavelength=1000, integrated_cross_section=1e-13)
    >>> np.testing.assert_allclose(out["normalized_flux"], [np.exp(-1)])
    >>> np.testing.assert_allclose(out["dv90"], 9)
    """
    wave, stretch = _frame(rest_wavelength, redshift)
    strength = quantity_value(integrated_cross_section, "cm^2 km s^-1", "integrated_cross_section")
    edges = edge_values(result["velocity_edges"], "velocity_edges", _SPEED)
    column = _channel(result["velocity_column"], "velocity_column", "cm^-2", edges)
    if strength <= 0 or edges[0] <= -_C:
        raise ValueError("Require positive cross section and positive implied wavelengths.")
    widths = np.diff(edges)
    tau = column * strength / widths
    if not np.isfinite(tau).all():
        raise ValueError("Expected a finite channel optical depth.")
    return _measure(
        edges,
        -np.expm1(-tau),
        tau,
        edges,
        rest_scale=wave / _C,
        stretch=stretch,
        weight=weight,
        edge_precision=_edge_precision(result["velocity_edges"], _SPEED),
        column=column,
    )


@PostprocessorBase.dataclass
class SightlineAbsorption(PostprocessorBase[dict[str, SimArray]]):
    """Measure absorption downstream of a Sightline with velocity channels.

    Parameters
    ----------
    rest_wavelength : length
        Transition wavelength in the source frame, bare in Angstrom.
    integrated_cross_section : quantity
        Line strength integrated over velocity, in cm² km/s.
    redshift : float, default 0
        Source redshift relative to the observer.
    weight : {"depth", "optical_depth"}
        Use the continuum deficit or optical depth for velocity percentiles.
    source : calculator
        Sightline providing velocity_edges and velocity_column for the selected
        species.

    Returns
    -------
    dict
        .run(sim).value contains channel optical_depth and normalized_flux, rest
        and observed equivalent widths in Angstrom, velocity percentiles and dv90
        in km/s.

    See Also
    --------
    sightline_absorption : Analyze existing velocity channels.

    Notes
    -----
    Each channel uses constant optical depth equal to column times line strength
    divided by velocity width. The single-channel example therefore measures 90
    percent of the bin width regardless of the intrinsic line width.

    Examples
    --------
    For gas with hydrogen at (0.5, 0.5, 0.5) kpc, use one velocity channel
    enclosing the -10 km/s line. The smoothing length is 0.4 kpc and nH is 1
    cm^-3.

    >>> import numpy as np
    >>> from pynbodyext.properties import SightlineAbsorption, Sightline
    >>> src = Sightline([0.5, 0.5, -1], [0.5, 0.5, 2], "nH", velocity_edges=[-20, 0])
    >>> out = SightlineAbsorption(1000, 1e-21, source=src)(gas)
    >>> np.testing.assert_allclose(out["dv90"], 18)
    """

    signature_name = "pynbodyext.properties.SightlineAbsorption"
    signature_version = 2

    rest_wavelength: Any
    integrated_cross_section: Any
    redshift: float = 0.0
    weight: Literal["depth", "optical_depth"] = "depth"

    def process(self, value: Mapping[str, Any]) -> dict[str, SimArray]:
        """Derive optical depths, equivalent widths and velocity widths from the sightline's channel columns."""
        return sightline_absorption(
            value,
            rest_wavelength=self.rest_wavelength,
            integrated_cross_section=self.integrated_cross_section,
            redshift=self.redshift,
            weight=self.weight,
        )


def column_density_distribution(column: ArrayLike, edges: ArrayLike, *, delta_x: ArrayLike) -> dict[str, Any]:
    """Count one column per representative sightline per absorption path.

    Parameters
    ----------
    column : array-like
        One linear column per sightline in cm^-2.
    edges : array-like
        Positive increasing linear bin edges in cm^-2.
    delta_x : array-like
        Dimensionless path per sightline, scalar or matching column.

    Returns
    -------
    dict
        Binned counts and density per linear column and unit absorption path, in
        cm².

    See Also
    --------
    absorption_path : Obtain the path from a redshift interval.

    Notes
    -----
    Inputs and bin edges are linear columns in cm^-2. delta_x is the
    dimensionless absorption distance per sightline, scalar or the same
    shape as column. A masked or NaN column removes that sightline's path.
    Measured zeros and columns outside the requested bins retain their
    paths. Bins include the lower and final upper edges. Density is
    counts / (sum(delta_x) * delta_N), undefined without measured paths.

    Logarithmic bins still give a density per linear column.

    Examples
    --------
    One absorber in a bin of width 2 cm^-2 over total path 4.

    >>> import numpy as np
    >>> from pynbodyext.properties import column_density_distribution
    >>> out = column_density_distribution([2.0], [1, 3], delta_x=4)
    >>> np.testing.assert_allclose(out["density"], [0.125])
    """
    n = column_values(column, "column", "cm^-2", vector=False)
    valid = ~np.isnan(n)
    if np.any(n < 0) or np.any(np.isinf(n)):
        raise ValueError("Use nonnegative finite columns or missing values.")
    distances = column_values(delta_x, "delta_x", "1", vector=False)
    if distances.ndim == 0:
        distances = np.broadcast_to(distances, n.shape)
    if distances.shape != n.shape or not np.isfinite(distances[valid]).all() or np.any(distances[valid] <= 0):
        raise ValueError("Provide positive absorption distances per observed column.")
    bounds, axis = sample_axis(edges, "cm^-2")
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
