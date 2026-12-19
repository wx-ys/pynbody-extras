"""Stellar growth curves and the shape of regions selected by surface brightness."""

import math
from itertools import chain
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for

from ._gas import _boundaries, freeze_axis, gas_scalar
from .columns import _scalar
from .kinematics import _angle
from .star_formation import _axis, _check_names

__all__ = ["StellarPhotometry", "isophote_shape"]


def _radii(sorted_radius: np.ndarray, weights: np.ndarray, fractions: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Lower inverse CDF. Re-sum blocks accurately to avoid long cumulative rounding drift."""
    total = math.fsum(weights)
    result = np.full(len(fractions), np.nan)
    if total:
        for j, (numerator, denominator) in enumerate(fractions):
            target = total / denominator * numerator
            lo, hi = 0, len(weights) - 1
            before: list[float] = []
            while lo < hi:
                mid = (lo + hi) // 2
                block = math.fsum(weights[lo : mid + 1])
                prefix = math.fsum((*before, block))
                reached = prefix >= target
                if math.isclose(prefix, target, rel_tol=8 * np.finfo(float).eps, abs_tol=math.ulp(target)):
                    # Near equality, compare the two sides directly. At 20, 50
                    # and 80 percent the factors are exact powers of two.
                    left = weights[: mid + 1] * (denominator - numerator)
                    right = weights[mid + 1 :] * (-numerator)
                    reached = math.fsum(chain(left, right)) >= 0
                if reached:
                    hi = mid
                else:
                    before.append(block)
                    lo = mid + 1
            result[j] = sorted_radius[lo]
    return result


def _flux(mags: np.ndarray) -> np.ndarray:
    # Shift before exponentiation, even when every magnitude is far from zero.
    with np.errstate(over="ignore", under="ignore"):
        return 10.0 ** (-0.4 * (mags - mags.min(initial=np.inf)))


@PropertyBase.dataclass
class StellarPhotometry(PropertyBase[dict[str, Any]]):
    """Measure stellar light radii on the full input view and colours in radial bins.

    Select and centre stars upstream. projected=True uses the current xy plane,
    False the spherical radius. Bare radial_edges are physical kpc. Bins are
    left-closed and include the very last edge. Edges restrict colours only.
    The radius enclosing a fraction is the first sampled radius reaching it,
    without interpolation. All stars at a tied radius enter together.

    Supply fields containing nonnegative linear luminosities in compatible
    units. In the first field's units, magnitude is zero_point - 2.5 log10(sum L), with
    one additive zero point per field (default zero). For supplied magnitudes,
    set magnitudes=True and omit zero_points. Use calibrated fields in a common
    photometric system. magnitude has shape (bands, rings), color is the
    difference of consecutive rows. Empty or dark rings have undefined magnitudes.
    concentration is 5 log10(r80/r20). half_light_to_mass divides r50 by the
    stellar half-mass radius. Undefined radii and ratios are NaN.
    """

    signature_name = "pynbodyext.properties.StellarPhotometry"

    fields: tuple[str, ...] = Param.static()
    radial_edges: Param[Any] = Param(target_units="kpc")
    magnitudes: bool = Param.static(default=False, kw_only=True)
    projected: bool = Param.static(default=True, kw_only=True)
    zero_points: tuple[float, ...] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges")
        if not isinstance(self.fields, (tuple, list)) or not self.fields:
            raise ValueError("Supply at least one photometric field in a sequence.")
        _check_names(*self.fields)
        if len(set(self.fields)) != len(self.fields):
            raise ValueError("Photometric fields must be distinct.")
        if not isinstance(self.magnitudes, bool) or not isinstance(self.projected, bool):
            raise ValueError("magnitudes and projected must be boolean.")
        if self.zero_points is not None:
            zp = np.asarray(self.zero_points)
            if (
                self.magnitudes
                or zp.shape != (len(self.fields),)
                or zp.dtype.kind not in "iuf"
                or not np.isfinite(zp).all()
            ):
                raise ValueError("Use one finite zero point per linear field only.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        if isinstance(values["radial_edges"], (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "radial_edges"))
            values["radial_edges"] = [
                resolve_value_for(resolver, edge, target_units="kpc") for edge in values["radial_edges"]
            ]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        if len(sim.star) != len(sim):
            raise ValueError("Select stars before measuring photometry.")
        axis = _axis("radial_edges", params.radial_edges)
        pos = sim["pos"]
        dim = 2 if params.projected else 3
        r = np.hypot.reduce(np.asarray(pos, dtype=float)[:, :dim], axis=1) * pos.units.ratio(
            "kpc", **sim.conversion_context()
        )
        if not np.isfinite(r).all():
            raise ValueError("Stellar radii must be finite.")
        order = np.argsort(r, kind="stable")
        distance = r[order]
        half_mass = _radii(distance, gas_scalar(sim, "mass", "Msol")[order], ((1, 2),))[0]
        ring, inside = axis.assign(distance)
        count = np.bincount(ring[inside], minlength=len(axis.mins))
        starts = np.searchsorted(distance, axis.edges[0]) + np.r_[0, count.cumsum()]
        radii = np.empty((len(params.fields), 3))
        mags = np.full((len(params.fields), len(count)), np.nan)
        target: Any = "1"
        if not params.magnitudes:
            with sim.lazy_derive_off:
                first = sim[params.fields[0]]
            if units.has_unit(first):
                target = first.units
        for i, name in enumerate(params.fields):
            values = gas_scalar(sim, name, target, signed=params.magnitudes)[order]
            weights = _flux(values) if params.magnitudes else values
            radii[i] = _radii(distance, weights, ((1, 5), (1, 2), (4, 5)))
            for j in np.flatnonzero(count):
                data = values[starts[j] : starts[j + 1]]
                if params.magnitudes:
                    mags[i, j] = data.min() - 2.5 * math.log10(math.fsum(_flux(data)))
                else:
                    light = math.fsum(data)
                    if light:
                        zp = 0 if params.zero_points is None else params.zero_points[i]
                        mags[i, j] = zp - 2.5 * math.log10(light)
        r20, r50, r80 = radii.T
        concentration = np.full(len(r20), np.nan)
        ok = r20 > 0
        concentration[ok] = 5 * (np.log10(r80[ok]) - np.log10(r20[ok]))
        return {
            "fields": tuple(params.fields),
            "profile_axes": {"count": 0, "magnitude": 1, "color": 1},
            "profile_definition": {
                "bands": tuple(params.fields),
                "projected": params.projected,
                "input_magnitudes": params.magnitudes,
                "luminosity_unit": str(target),
                "zero_points": None if params.zero_points is None else tuple(map(float, params.zero_points)),
            },
            "radial_edges": SimArray(axis.edges, "kpc"),
            "count": count,
            "r20": SimArray(r20, "kpc"),
            "r50": SimArray(r50, "kpc"),
            "r80": SimArray(r80, "kpc"),
            "concentration": concentration,
            "half_mass_radius": SimArray(half_mass, "kpc"),
            "half_light_to_mass": r50 / half_mass if half_mass > 0 else np.full_like(r50, np.nan),
            "magnitude": mags,
            "color": mags[:-1] - mags[1:],
        }


def isophote_shape(
    data: Any, threshold: Any, *, upper: Any = None, x_edges: Any = None, y_edges: Any = None
) -> dict[str, Any]:
    """Area and unweighted geometric shape of a surface-brightness selection.

    Pass a 2-D image in (row y, column x) order. Include every finite pixel
    at or above threshold, or in [threshold, upper) for a brightness band.
    Edges default to unit pixels starting at zero. Supply both axes in common
    coordinates or as compatible SimArrays. First and second moments integrate
    each rectangle, including its finite width. Ellipticity is 1-b/a from
    principal RMS lengths. Position angles run from +x towards +y modulo
    180 degrees and are undefined for round or empty selections.
    """
    target = data.units if units.has_unit(data) else "1"
    lo = _scalar(threshold, target, "threshold")
    hi = np.inf if upper is None else _scalar(upper, target, "upper")
    pixels = np.asarray(data)
    if pixels.ndim != 2 or pixels.dtype.kind not in "iuf" or hi <= lo:
        raise ValueError("Use real 2-D data and upper > threshold.")
    if bool(units.has_unit(x_edges)) != bool(units.has_unit(y_edges)):
        raise ValueError("Supply units for both spatial axes or neither.")
    length = x_edges.units if units.has_unit(x_edges) else units.Unit("1")

    def edges(values: Any, n: int) -> np.ndarray:
        if values is None:
            return np.arange(n + 1, dtype=float)
        if units.has_unit(values):
            values = values.in_units(length)
        result = _boundaries(values, "edges")
        if len(result) != n + 1:
            raise ValueError("Edges must match the image dimensions.")
        return result

    x, y = edges(x_edges, pixels.shape[1]), edges(y_edges, pixels.shape[0])
    row, col = np.nonzero((pixels >= lo) & (pixels < hi) & ~np.ma.getmaskarray(data))
    dx, dy = np.diff(x)[col], np.diff(y)[row]
    weight = dx * dy
    area = weight.sum()
    point = np.full(2, np.nan)
    ratio = pa = np.nan
    if area:
        xy = np.column_stack((x[col] + dx / 2, y[row] + dy / 2))
        point = np.average(xy, axis=0, weights=weight)
        xy -= point
        cov = xy.T @ (weight[:, None] * xy)
        cov += np.diag([weight @ (dx * dx), weight @ (dy * dy)]) / 12
        minor, major = np.linalg.eigvalsh(cov)
        ratio = np.sqrt(max(0.0, minor) / major)
        if major - minor > 1e-12 * major:
            pa = _angle(cov[0, 0] - cov[1, 1], 2 * cov[0, 1], 0.5)
    return {
        "area": SimArray(area, length**2),
        "centroid": SimArray(point, length),
        "axis_ratio": ratio,
        "ellipticity": 1 - ratio,
        "pa_deg": pa,
    }
