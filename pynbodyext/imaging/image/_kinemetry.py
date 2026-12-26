"""Validate a velocity detector and restore physical columns after the native fit."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.imaging.registration import factor
from pynbodyext.util.arrays import array_unit_source

from ._arrays import shape_hint
from ._ellipse import Detector, _number, _unit, detector, native_fit
from .kinemetry_profile import KinemetryProfile

if TYPE_CHECKING:
    from ._types import MaskLike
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


def error_map(error: Any) -> np.ndarray:
    """Orient an error field once and retain velocity units for replay."""
    from .data import as_image

    image = as_image(error)
    if image.data.dtype.kind not in "iuf":
        raise ValueError("error must be a real 2-D array of velocity uncertainties.")
    values = np.array(image.data, dtype=float)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    velocity = _speed_unit(image.units, image.conversion_context)
    if velocity is not None:
        values = SimArray(values, velocity)
    values.flags.writeable = False
    return values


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


def _errors(image: ImageData, error: Any, velocity: Any) -> np.ndarray | None:
    if error is None:
        return None
    values = error_map(error)
    if values.shape != image.shape:
        raise ValueError(shape_hint(image.shape, values.shape, name="error"))
    errors = np.asarray(values)
    if isinstance(values, SimArray):
        errors = errors * factor(values.units, velocity, image.conversion_context)
    if image.x_centers[-1] < image.x_centers[0]:
        errors = errors[:, ::-1]
    if image.y_centers[-1] < image.y_centers[0]:
        errors = errors[::-1]
    return errors


def fit(
    image: ImageData,
    sma: Any,
    *,
    x0: float | None,
    y0: float | None,
    pa_deg: float | None,
    q: float | None,
    q_bounds: tuple[float, float],
    n_samples: int | None,
    min_coverage: float,
    min_k1: float,
    mask: MaskLike,
    error: np.typing.ArrayLike | None,
) -> KinemetryProfile:
    native = native_fit("kinemetry")
    grid = detector(image, mask, x0, y0)
    context = image.conversion_context
    length = _unit(image.x_units, context)
    velocity = _speed_unit(image.units, context)
    low, high = ratio_bounds(q_bounds)
    if q is not None:
        q = _number(q, "q")
    pa = None if pa_deg is None else float(np.deg2rad(_number(pa_deg, "pa_deg") % 360))
    min_coverage = _number(min_coverage, "min_coverage")
    min_k1 = _number(min_k1, "min_k1")
    if min_k1 < 0:
        raise ValueError("min_k1 must be nonnegative.")
    if n_samples is not None and (
        not isinstance(n_samples, (int, np.integer)) or not 12 <= n_samples <= 65536 or n_samples % 2
    ):
        raise ValueError("n_samples must be an even integer from 12 to 65536.")
    radii = _radii(sma, grid, length, context)
    errors = _errors(image, error, velocity)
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
    )
    result["sma"] = radii
    result["x0"] = np.full_like(radii, grid.xc)
    result["y0"] = np.full_like(radii, grid.yc)
    result["coverage"] = result["ndata"] / (result["ndata"] + result["nflag"])
    result["q_at_bound"] = ((result["q"] == low) | (result["q"] == high)) & (q is None)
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
