"""Stellar growth curves and the shape of regions selected by surface brightness."""

import math
from itertools import chain
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes._sequences import _resolve_sequence, freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import stellar_axis
from pynbodyext.kernels.intervals import stable_rows
from pynbodyext.kernels.photometry import bands, validate
from pynbodyext.util._particle_fields import gas_scalar, profile_radii
from pynbodyext.util._stellar_inputs import band_columns

__all__ = ["StellarPhotometry"]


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

    Select stars and centre the positions before evaluation. Supply mass and
    calibrated bands.

    Parameters
    ----------
    fields : sequence of str
        Ordered luminosity or magnitude fields on the stellar sample.
    radial_edges : sequence
        Increasing physical radii in kpc for the colour profiles.
    magnitudes : bool, default False
        Convert stellar magnitudes to linear weights before addition.
    projected : bool, default True
        Use xy radii. False includes the z displacement.
    zero_points : sequence, optional
        Additive magnitude offsets for the linear bands.

    Returns
    -------
    dict
        .run(sim).value contains per-band r20, r50, r80 (kpc), concentration,
        half_light_to_mass and the magnitude and colour profiles.

    See Also
    --------
    isophote_shape : Measure projected shape from a brightness image.

    Notes
    -----
    Select and centre stars upstream. projected=True uses the current xy plane,
    False the spherical radius. Bare radial_edges are physical kpc. Bins are
    left-closed and include the very last edge. Binned light uses the rxy
    or r coordinate. The growth curve uses full-sample double-precision
    distances from the positions, including stars outside the bins.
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

    Examples
    --------
    For centred stars at radii 1 and 2 kpc emitting 2 and 1 W respectively, find
    the discrete half-light radius.

    >>> import numpy as np
    >>> from pynbodyext.properties import StellarPhotometry
    >>> result = StellarPhotometry(("light",), [0, 3])(stars)
    >>> np.testing.assert_allclose(result["r50"].in_units("kpc"), [1])
    """

    signature_name = "pynbodyext.properties.StellarPhotometry"
    signature_version = 1

    fields: tuple[str, ...] = Param.static()
    radial_edges: Param[Any]
    magnitudes: bool = Param.static(default=False, kw_only=True)
    projected: bool = Param.static(default=True, kw_only=True)
    zero_points: tuple[float, ...] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges")
        validate(self.fields, self.magnitudes, self.zero_points)
        if not isinstance(self.projected, bool):
            raise ValueError("magnitudes and projected must be boolean.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve each stellar photometry bin edge as a physical radius in kpc."""
        values = super().resolve_params(runtime)
        _resolve_sequence(runtime, values, "radial_edges", "kpc", deferred="float64")
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure light radii across the stellar view and colours in the specified radial bins."""
        if len(sim.star) != len(sim):
            raise ValueError("Select stars before measuring photometry.")
        axis = stellar_axis("radial_edges", params.radial_edges)
        pos = sim["pos"]
        dim = 2 if params.projected else 3
        r = np.hypot.reduce(np.asarray(pos, dtype=float)[:, :dim], axis=1) * pos.units.ratio(
            "kpc", **sim.conversion_context()
        )
        if not np.isfinite(r).all():
            raise ValueError("Stellar radii must be finite.")
        order = np.argsort(r, kind="stable")
        distance = r[order]
        del r
        half_mass = _radii(distance, gas_scalar(sim, "mass", "Msol")[order], ((1, 2),))[0]
        # Field precision can put a star in a different ring than its
        # geometric norm. Group photometry independently of the global CDF.
        ring, inside = axis.assign(profile_radii(sim, projected=params.projected))
        count, grouped = stable_rows(ring, inside, axis.nbins)
        del ring, inside
        starts = np.r_[0, count.cumsum()]
        radii = np.empty((len(params.fields), 3))

        def measure_radius(i: int, weights: np.ndarray) -> None:
            radii[i] = _radii(distance, weights[order], ((1, 5), (1, 2), (4, 5)))

        columns, target = band_columns(sim, params.fields, params.magnitudes)
        mags = bands(
            columns,
            grouped,
            count,
            starts,
            magnitudes=params.magnitudes,
            zero_points=params.zero_points,
            radius_measure=measure_radius,
        )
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
