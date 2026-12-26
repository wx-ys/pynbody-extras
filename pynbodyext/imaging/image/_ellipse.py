"""Prepare common ellipse coordinates, detector masks and native isophote sweeps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.imaging.registration import factor, fixed_unit
from pynbodyext.util import deps
from pynbodyext.util.arrays import array_unit_source

from ._arrays import aligned_mask, typical_width, validity_mask
from .isophote_profile import IsophoteList

if TYPE_CHECKING:
    from ._types import MaskLike
    from .data import ImageData


def _number(value: Any, name: str) -> float:
    array = np.asarray(value)
    if (
        array.ndim
        or array.dtype.kind not in "iuf"
        or units.has_unit(array_unit_source(value))
        or np.ma.is_masked(value)
        or not np.isfinite(array)
    ):
        raise ValueError(f"{name} must be a finite bare number.")
    return float(array)


def _radii(
    sma: Any,
    sma0: float | None,
    minsma: float | None,
    maxsma: float | None,
    step: float,
    linear: bool,
    pixel: float,
    span: float,
) -> tuple[np.ndarray, int]:
    step = _number(step, "step")
    if step <= 0:
        raise ValueError("step must be positive.")
    if sma0 is not None:
        sma0 = _number(sma0, "sma0")
    if sma is not None:
        if minsma is not None or maxsma is not None:
            raise ValueError("Choose explicit sma or generated limits minsma and maxsma.")
        values = np.atleast_1d(sma)
        if (
            values.ndim != 1
            or values.dtype.kind not in "iuf"
            or not values.size
            or units.has_unit(array_unit_source(sma))
            or np.ma.is_masked(sma)
        ):
            raise ValueError("sma requires a bare real scalar or nonempty vector in x-axis units.")
        radii = np.array(values, dtype=float)
        if not np.all(np.isfinite(radii)) or radii[0] <= 0 or np.any(np.diff(radii) <= 0):
            raise ValueError("sma must be finite, strictly increasing and positive.")
        index = len(radii) // 2 if sma0 is None else int(np.argmin(np.abs(radii - sma0)))
        if sma0 is not None and not np.isclose(sma0, radii[index], rtol=1e-12, atol=0):
            raise ValueError("sma0 must match an explicit sma.")
        return radii, index

    lo = 2 * pixel if minsma is None else _number(minsma, "minsma")
    hi = span / 2 if maxsma is None else _number(maxsma, "maxsma")
    start = min(hi, max(lo, 10 * pixel)) if sma0 is None else sma0
    if not 0 < lo <= start <= hi or not np.isfinite(hi):
        raise ValueError("Require 0 < minsma <= sma0 <= maxsma.")
    if linear:
        inner, outer = (start - lo) / step, (hi - start) / step
    else:
        inner, outer = np.log(start / lo) / np.log1p(step), np.log(hi / start) / np.log1p(step)
    if not inner + outer < 100000:
        raise ValueError("step is too small. Generate at most 100000 radii.")
    index = int(inner + 1e-10)
    offsets = np.arange(-index, int(outer + 1e-10) + 1)
    return (start + offsets * step if linear else start * np.exp(offsets * np.log1p(step))), index


def _unit(label: Any, context: dict[str, float]) -> Any:
    if label is None or isinstance(label, units.NoUnit):
        return None
    try:
        parsed = units.Unit(label)
    except (units.UnitsException, ValueError, KeyError):
        # An image may have a display-only label such as "objects".
        return None
    return fixed_unit(parsed, context) if context else parsed


@dataclass(frozen=True)
class Detector:
    """Increasing detector centres and lengths expressed in the x-axis unit."""

    pixels: np.ndarray
    x: np.ndarray
    y: np.ndarray
    pixel: float
    xc: float
    yc: float
    scale: float
    span: float


def detector(image: ImageData, mask: MaskLike, x0: float | None, y0: float | None) -> Detector:
    pixels = image.data
    if min(image.shape) < 2 or pixels.dtype.kind not in "iuf":
        raise ValueError("Use a real image with at least two rows and columns.")
    if mask is not None:
        pixels = np.where(validity_mask(pixels, aligned_mask(mask)), pixels, np.nan)
    scale = factor(image.y_units, image.x_units, image.conversion_context)
    pixel = min(typical_width(image.x_edges), typical_width(image.y_edges) * scale)
    x, y = image.x_centers, image.y_centers * scale
    if x[-1] < x[0]:
        x, pixels = x[::-1], pixels[:, ::-1]
    if y[-1] < y[0]:
        y, pixels = y[::-1], pixels[::-1]
    left, right, bottom, top = image.extent or (0, image.shape[1], 0, image.shape[0])
    xc = (left + right) / 2 if x0 is None else _number(x0, "x0")
    yc = (bottom + top) * scale / 2 if y0 is None else _number(y0, "y0")
    span = min(abs(right - left), abs(top - bottom) * scale)
    return Detector(pixels, x, y, pixel, xc, yc, scale, span)


def native_fit(name: str) -> Any:
    native = deps._native_symbol(name)
    if native is None:
        reason = deps.native_unavailable_reason() if deps.native_import_error() else "Rebuild pynbodyext._native."
        raise ImportError(f"{name} requires the C++ extension. {reason}", name=deps.NATIVE_MODULE) from (
            deps.native_import_error()
        )
    return native


def fit(
    image: ImageData,
    mask: MaskLike,
    sma: Any,
    sma0: float | None,
    minsma: float | None,
    maxsma: float | None,
    step: float,
    linear: bool,
    x0: float | None,
    y0: float | None,
    **options: Any,
) -> IsophoteList:
    native = native_fit("fit_isophotes")
    grid = detector(image, mask, x0, y0)
    for name, choices in (("method", ("auto", "classic", "simultaneous")), ("sampling", ("polar", "eccentric"))):
        if not isinstance(options[name], str) or options[name] not in choices:
            raise ValueError(f"{name} must be one of {choices}.")
    for name in ("eps", "pa", "fflag", "conver", "sclip"):
        options[name] = _number(options[name], name)
    for name in ("minit", "maxit", "nclip"):
        if isinstance(options[name], bool) or not isinstance(options[name], (int, np.integer)):
            raise ValueError(f"{name} must be an integer.")
    for name in ("linear", "fix_center", "fix_eps", "fix_pa"):
        flag = linear if name == "linear" else options[name]
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError(f"{name} must be boolean.")

    context = image.conversion_context
    radii, seed = _radii(sma, sma0, minsma, maxsma, step, linear, grid.pixel, grid.span)
    result: dict[str, np.ndarray] = native(
        grid.pixels, grid.x, grid.y, radii, seed, grid.pixel, grid.xc, grid.yc, **options
    )
    if "_samples" not in result or "int_err_fit" not in result:
        raise ImportError("Rebuild pynbodyext._native for isophote fitting.", name=deps.NATIVE_MODULE)
    samples = result.pop("_samples")
    result["sma"] = radii
    result["valid"] = (result["stop_code"] == 0) | (result["stop_code"] == 4)
    # Photutils assigns an effective area of two pixels to bilinear samples.
    result["sarea"] = np.full(radii.shape, 2.0)
    result["pix_stddev"] = np.sqrt(result["sarea"]) * result["rms"]

    length, intensity = _unit(image.x_units, context), _unit(image.units, context)
    if length is not None:
        samples = SimArray(samples, length)
        for key in ("sma", "x0", "y0", "x0_err", "y0_err"):
            result[key] = SimArray(result[key], length)
    if intensity is not None:
        for key in ("intens", "rms", "int_err", "int_err_fit", "pix_stddev", "tflux_e", "tflux_c"):
            result[key] = SimArray(result[key], intensity)
    if length is not None or intensity is not None:
        gradient = (intensity or units.Unit("1")) / (length or units.Unit("1"))
        for key in ("grad", "grad_error"):
            result[key] = SimArray(result[key], gradient)
    offsets = np.concatenate(([0], np.cumsum(result["ndata"], dtype=np.intp)))
    positions = tuple(samples[start:stop] for start, stop in zip(offsets[:-1], offsets[1:], strict=True))
    return IsophoteList(
        **result, _samples=positions, _y_scale=grid.scale, method=options["method"], sampling=options["sampling"]
    )
