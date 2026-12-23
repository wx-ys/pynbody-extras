"""Stellar growth curves and the shape of regions selected by surface brightness."""

import math
from itertools import chain
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.bins.photometry import bands, validate
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for

from ._gas import freeze_axis, gas_scalar
from .star_formation import _axis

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
        validate(self)
        if not isinstance(self.projected, bool):
            raise ValueError("magnitudes and projected must be boolean.")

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

        def measure_radius(i: int, weights: np.ndarray) -> None:
            radii[i] = _radii(distance, weights, ((1, 5), (1, 2), (4, 5)))

        mags, target = bands(sim, params, order, count, starts, measure_radius)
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
    from pynbodyext.imaging.image.isophotes import isophote_shape as measure_shape

    return measure_shape(data, threshold, upper=upper, x_edges=x_edges, y_edges=y_edges)
