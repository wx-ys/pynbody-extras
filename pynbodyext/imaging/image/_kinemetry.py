"""Validate a velocity detector and restore physical columns after the native fit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.imaging.registration import factor
from pynbodyext.util.arrays import array_unit_source

from ._ellipse import _number, _unit, native_fit
from .kinemetry_profile import KinemetryProfile

if TYPE_CHECKING:
    from ._ellipse import Detector
    from .data import ImageData


def semimajor_axes(sma: Any) -> tuple[float, ...] | SimArray | None:
    """Snapshot radii without discarding a physical scale or masked entries."""
    if sma is None:
        return None
    values = np.atleast_1d(sma)
    if values.ndim != 1 or values.dtype.kind not in "iuf" or not values.size or np.ma.is_masked(sma):
        raise ValueError("sma must be an unmasked, nonempty real scalar or vector.")
    radii = np.array(values, dtype=float)
    if not np.all(np.isfinite(radii)) or radii[0] <= 0 or np.any(np.diff(radii) <= 0):
        raise ValueError("sma must be finite, positive and strictly increasing.")
    if units.has_unit(array_unit_source(sma)):
        if not units.has_unit(sma):
            raise ValueError("Use one unit-bearing SimArray for sma.")
        radii.flags.writeable = False
        return SimArray(radii, sma.units)
    return tuple(map(float, radii))


def ratio_bounds(bounds: Any) -> tuple[float, float]:
    if np.shape(bounds) != (2,) or units.has_unit(array_unit_source(bounds)) or np.ma.is_masked(bounds):
        raise ValueError("q_bounds requires two bare axis ratios.")
    low, high = (_number(x, "q_bounds") for x in bounds)
    if not 0 < low < high <= 1:
        raise ValueError("Require 0 < lower q < upper q <= 1.")
    return low, high


class _Controls(NamedTuple):
    pa_deg: float | None
    q: float | None
    n_samples: int | None
    min_coverage: float
    min_k1: float


def fit_controls(
    pa_deg: float | None, q: float | None, n_samples: int | None, min_coverage: float, min_k1: float
) -> _Controls:
    """Give direct measurements and replayable plans identical immutable settings."""
    if pa_deg is not None:
        pa_deg = _number(pa_deg, "pa_deg") % 360
    if q is not None:
        q = _number(q, "q")
        if not 0 < q <= 1:
            raise ValueError("Require 0 < q <= 1.")
    min_coverage = _number(min_coverage, "min_coverage")
    if not 0 < min_coverage <= 1:
        raise ValueError("Require 0 < min_coverage <= 1.")
    min_k1 = _number(min_k1, "min_k1")
    if min_k1 < 0:
        raise ValueError("min_k1 must be nonnegative.")
    if n_samples is not None:
        if not isinstance(n_samples, (int, np.integer)) or not 12 <= n_samples <= 65536 or n_samples % 2:
            raise ValueError("n_samples must be an even integer from 12 to 65536.")
        n_samples = int(n_samples)
    return _Controls(pa_deg, q, n_samples, min_coverage, min_k1)


def _speed_unit(label: Any, context: dict[str, float]) -> Any:
    # Common FITS BUNIT spellings are not parsed by pynbody.
    if isinstance(label, str):
        label = {"km/s": "km s^-1", "m/s": "m s^-1"}.get(label, label)
    unit = _unit(label, context)
    if label is not None and not isinstance(label, units.NoUnit):
        if unit is None:
            raise ValueError("Expected velocity units or an unlabelled velocity image.")
        factor(unit, "km s^-1", context)
    return unit


def error_map(image: ImageData) -> np.ndarray:
    """Snapshot a detector uncertainty field with its velocity units for replay."""
    if image.data.dtype.kind not in "iuf":
        raise ValueError("error must be a real 2-D array of velocity uncertainties.")
    values = np.array(image.data, dtype=float)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    velocity = _speed_unit(image.units, image.conversion_context)
    if velocity is not None:
        values = SimArray(values, velocity)
    values.flags.writeable = False
    return values


def error_labels(image: ImageData) -> np.ndarray:
    """Keep arbitrary bin IDs without allocating a table up to the largest label."""
    data = image.data
    if data.dtype.kind not in "iu" or np.any(data < -1) or np.any(data > np.iinfo(np.int64).max):
        raise ValueError("error_bins requires nonnegative integer IDs or -1 outside the footprint.")
    labels = np.array(data, dtype=np.int64)
    labels.flags.writeable = False
    return labels


def _radii(sma: Any, grid: Detector, length: Any, context: dict[str, float]) -> np.ndarray:
    explicit = semimajor_axes(sma)
    if explicit is None:
        indices = np.arange(1, 150)
        radii = (indices + 1.1**indices) * grid.pixel
        radii = radii[radii <= grid.span / 2]
        if not radii.size:
            raise ValueError("Image too small for automatic radii. Supply sma explicitly.")
        return radii
    radii = np.asarray(explicit, dtype=float)
    if isinstance(explicit, SimArray):
        radii = radii * factor(explicit.units, length, context)
    return radii


def _errors(
    image: ImageData, error: ImageData | None, error_bins: ImageData | None, velocity: Any
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if error is None:
        if error_bins is not None:
            raise ValueError("error_bins requires a velocity error map.")
        return None, None
    values = error_map(error)
    errors = np.asarray(values)
    if isinstance(values, SimArray):
        errors = errors * factor(values.units, velocity, image.conversion_context)
    columns = slice(None, None, -1 if image.x_centers[-1] < image.x_centers[0] else 1)
    rows = slice(None, None, -1 if image.y_centers[-1] < image.y_centers[0] else 1)
    labels = None if error_bins is None else error_labels(error_bins)[rows, columns]
    return errors[rows, columns], labels


def fit(
    image: ImageData,
    grid: Detector,
    sma: Any,
    *,
    pa_deg: float | None,
    q: float | None,
    q_bounds: tuple[float, float],
    n_samples: int | None,
    min_coverage: float,
    min_k1: float,
    error: ImageData | None,
    error_bins: ImageData | None,
) -> KinemetryProfile:
    native = native_fit("kinemetry")
    context = image.conversion_context
    length = _unit(image.x_units, context)
    velocity = _speed_unit(image.units, context)
    low, high = ratio_bounds(q_bounds)
    pa_deg, q, n_samples, min_coverage, min_k1 = fit_controls(pa_deg, q, n_samples, min_coverage, min_k1)
    pa = None if pa_deg is None else float(np.deg2rad(pa_deg))
    radii = _radii(sma, grid, length, context)
    errors, labels = _errors(image, error, error_bins, velocity)
    result: dict[str, np.ndarray] = native(
        grid.pixels,
        grid.x,
        grid.y,
        radii,
        grid.pixel,
        grid.xc,
        grid.yc,
        pa,
        q,
        low,
        high,
        min_coverage,
        n_samples or 0,
        errors,
        labels,
    )
    result["sma"] = radii
    result["x0"] = np.full_like(radii, grid.xc)
    result["y0"] = np.full_like(radii, grid.yc)
    result["coverage"] = result["ndata"] / (result["ndata"] + result["nflag"])
    # The final direct-search step before halving can be twice the 1e-8
    # stopping tolerance. Preserve the measured q even inside this margin.
    margin = np.minimum(result["q"] - low, high - result["q"])
    result["q_at_bound"] = (margin <= 2e-8) & (q is None)
    for order in (1, 3, 5):
        result[f"k{order}"] = np.hypot(result[f"a{order}"], result[f"b{order}"])
    k1 = result["k1"]
    scale = np.maximum.reduce([np.abs(result["a0"]), result["k3"], result["k5"], result["rms"]])
    weak = k1 <= np.maximum(min_k1, 64 * np.finfo(float).eps * scale)
    result["stop_code"][weak] = 6
    if q is None:
        result["q"][weak] = np.nan
        result["q_at_bound"][weak] = False
    result["valid"] = np.isin(result["stop_code"], [0, 4])
    axis = np.rad2deg(result.pop("pa"))
    result["axis_pa_deg"] = axis
    result["pa_deg"] = np.where(weak, np.nan, (axis + 180 * (result["b1"] < 0)) % 360)
    result["k5_over_k1"] = np.divide(result["k5"], k1, where=~weak, out=np.full_like(k1, np.nan))
    result["k5_over_k1_err"][weak] = np.nan
    if length is not None:
        for name in ("sma", "x0", "y0"):
            result[name] = SimArray(result[name], length)
    if velocity is not None:
        for name in ("a0", "a1", "b1", "a3", "b3", "a5", "b5", "k1", "k3", "k5", "k1_err", "k5_err", "rms"):
            result[name] = SimArray(result[name], velocity)
    return KinemetryProfile(**result, _y_scale=grid.scale)
