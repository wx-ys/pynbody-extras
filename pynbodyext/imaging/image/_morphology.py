"""Numerical kernels for segmented galaxy flux and moment measurements."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .data import ImageData


def _flux(image: ImageData, valid: np.ndarray, surface_brightness: bool) -> np.ndarray:
    """Selected fluxes in units of peak absolute flux."""
    if not isinstance(surface_brightness, (bool, np.bool_)):
        raise TypeError("surface_brightness must be a boolean.")
    if np.iscomplexobj(image.data):
        raise ValueError("Pixel flux must be real.")
    flux = np.asarray(image.data[valid], dtype=float)
    if surface_brightness and image.x_edges is not None and image.y_edges is not None:
        row, col = np.nonzero(valid)
        flux *= np.abs(np.diff(image.x_edges)[col] * np.diff(image.y_edges)[row])
    peak = np.max(np.abs(flux), initial=0.0)
    if not np.isfinite(peak) or peak == 0:
        raise ValueError("Select pixels with finite, nonzero total absolute flux.")
    flux /= peak
    return flux


def gini(image: ImageData, valid: np.ndarray, surface_brightness: bool) -> float:
    """Compute the finite-sample Gini coefficient of absolute fluxes."""
    flux = _flux(image, valid, surface_brightness)
    n = flux.size
    if n < 2:
        raise ValueError("Gini requires at least two selected finite pixels.")
    ordered = np.sort(np.abs(flux))
    weights = 2 * np.arange(n, dtype=float) + 1 - n
    return float(np.sum(weights * ordered) / ((n - 1) * ordered.sum()))


def _y_scale(image: ImageData) -> float:
    """Express vertical distances in the horizontal coordinate unit."""
    from pynbody import units

    x, y = image.x_units, image.y_units
    if (x is None or isinstance(x, units.NoUnit)) and (y is None or isinstance(y, units.NoUnit)):
        return 1.0
    if isinstance(x, str) and isinstance(y, str) and x == y:
        return 1.0
    message = "M20 requires compatible x and y units on both axes."
    if x is None or y is None:
        raise ValueError(message)
    try:
        return float(units.Unit(y).ratio(x, **image.conversion_context))
    except (KeyError, ValueError, units.UnitsException) as exc:
        raise ValueError(message) from exc


def m20(image: ImageData, valid: np.ndarray, surface_brightness: bool) -> float:
    """Log fraction of second moment in the pixels reaching 20% of the flux."""
    flux = _flux(image, valid, surface_brightness)
    if np.any(flux < 0):
        raise ValueError("M20 requires non-negative flux in the selected pixels.")
    row, col = np.nonzero(valid)
    x = image.x_centers[col]
    y = image.y_centers[row]
    # A local origin avoids losing precision on grids far from zero.
    peak = flux.argmax()
    x -= x[peak]
    y -= y[peak]
    y *= _y_scale(image)
    x -= np.average(x, weights=flux)
    y -= np.average(y, weights=flux)
    moment = flux * (x**2 + y**2)
    total = moment.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("M20 requires a positive, finite total second moment.")
    ordered = np.sort(flux)[::-1]
    # Exact 20% prefixes and equal bin widths can differ by a few ulps.
    tolerance = 1e-12
    cutoff = ordered[np.searchsorted(ordered.cumsum(), (1 - tolerance) * ordered.sum() / 5)]
    bright = moment[flux >= (1 - tolerance) * cutoff].sum()
    return float(np.log10(bright / total)) if bright else -np.inf
