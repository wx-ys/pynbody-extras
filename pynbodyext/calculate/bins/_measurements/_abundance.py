"""Mass budgets, abundance ratios and gradients of physical radial profiles."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate.bins._values import linear_fit
from pynbodyext.util._particle_fields import gas_scalar, scalar_weights

from ._radial import _radial_groups

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins.result import BinNDResult


# Adopted relative atomic masses. For other element fields or a different
# abundance scale pass both masses explicitly as part of the recipe.
_ATOMIC_MASSES = {
    "H": 1.008,
    "He": 4.003,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "Ne": 20.180,
    "Mg": 24.305,
    "Si": 28.085,
    "S": 32.06,
    "Ca": 40.078,
    "Fe": 55.845,
}


def _pair(values: Any, name: str) -> tuple[float, float]:
    pair = np.asarray(values)
    if pair.shape != (2,) or pair.dtype.kind not in "iuf" or not np.isfinite(pair).all():
        raise ValueError(f"{name} must contain two finite real values.")
    return float(pair[0]), float(pair[1])


def _count(sim: SimSnap, bins: BinNDResult | None) -> np.ndarray:
    if bins is None:
        return np.array([len(sim)])
    _radial_groups(sim, bins)
    if not np.isfinite(np.asarray(sim[bins.axes[0].prop])).all():
        raise ValueError("Radial coordinates must be finite.")
    if np.any(bins.mins < 0) or not np.isfinite(bins.maxs).all():
        raise ValueError("bins must define finite nonnegative radii.")
    if bins.model.bin_indptr is None or bins.model.bin_data is None:
        raise ValueError("bins must retain particle membership.")
    return np.diff(bins.model.bin_indptr)


def _source_budget(
    sim: SimSnap, params: Any, mass: np.ndarray, x: np.ndarray, total: Callable[[np.ndarray], np.ndarray]
) -> dict[str, np.ndarray]:
    """Check the per-particle budget before combining independent channels."""

    def precision(field: str) -> float:
        dtype = sim[field].dtype
        return float(np.finfo(dtype).eps) if dtype.kind == "f" else 0.0

    accounted = np.zeros_like(x)
    tolerance = x * (precision(params.numerator) + len(params.source_fields) * np.finfo(float).eps)
    source_mass = {}
    for name in params.source_fields:
        source = gas_scalar(sim, name, "1")
        if np.any(source > 1):
            raise ValueError("Each source mass fraction must be between zero and one.")
        accounted += source
        tolerance += source * precision(name)
        source_mass[name] = total(mass * source)
    if np.any(accounted - x > tolerance):
        raise ValueError("Combined source_fields exceed the numerator element fraction on a particle.")
    return source_mass


def gradient(
    lower: np.ndarray, upper: np.ndarray, logarithm: np.ndarray, fit_range: tuple[float, float] | None
) -> dict[str, Any]:
    """Unweighted slope of the logarithmic abundance at physical midpoints in kpc."""
    result: dict[str, Any] = {}
    radius = (np.asarray(lower, dtype=float) + np.asarray(upper, dtype=float)) / 2
    use = np.isfinite(logarithm)
    if fit_range is not None:
        use &= (radius >= fit_range[0]) & (radius <= fit_range[1])
    result["fit_count"] = int(use.sum())
    result["gradient_dex_per_kpc"], _ = linear_fit(radius[use], logarithm[use])
    return result


def validate_fit_range(bounds: tuple[float, float] | None) -> None:
    if bounds is not None:
        low, high = _pair(bounds, "fit_range_kpc")
        if not 0 <= low < high:
            raise ValueError("fit_range_kpc requires bins and increasing nonnegative bounds.")


def validate(settings: Any) -> None:
    """Check both calculator arguments and the static settings of a bin query."""
    if any(
        not isinstance(field, str) or not field.strip()
        for field in (settings.numerator, settings.denominator, settings.weight_field)
    ):
        raise ValueError("Element and weight fields require nonempty names.")
    if (
        not isinstance(settings.source_fields, tuple)
        or any(not isinstance(name, str) or not name.strip() for name in settings.source_fields)
        or len(set(settings.source_fields)) != len(settings.source_fields)
        or {settings.numerator, settings.denominator}.intersection(settings.source_fields)
    ):
        raise ValueError("source_fields must be a tuple of distinct field names separate from both elements.")
    if settings.atomic_masses is None:
        if settings.numerator not in _ATOMIC_MASSES or settings.denominator not in _ATOMIC_MASSES:
            raise ValueError("Supply atomic_masses for nonstandard element names.")
    elif min(_pair(settings.atomic_masses, "atomic_masses")) <= 0:
        raise ValueError("atomic_masses must be positive.")
    if settings.solar_ratio is not None:
        value = np.asarray(settings.solar_ratio)
        if value.shape != () or value.dtype.kind not in "iuf" or not 0 < value < np.inf:
            raise ValueError("solar_ratio must be a finite positive number ratio.")


def measure(sim: SimSnap, bins: BinNDResult | None, params: Any) -> dict[str, Any]:
    """Accumulate one set of element and source budgets on the selected particles."""
    x = gas_scalar(sim, params.numerator, "1")
    y = gas_scalar(sim, params.denominator, "1")
    if np.any(x > 1) or np.any(y > 1):
        raise ValueError("Each element mass fraction must be between zero and one.")
    mass = gas_scalar(sim, "mass", "Msol")
    weights, weight_units = scalar_weights(sim, params.weight_field, mass=mass)
    count = _count(sim, bins)
    size = count.size
    if bins is not None:
        order = bins.model.bin_data
        assert bins.model.bin_indptr is not None and order is not None  # checked by _count
        occupied = count > 0
        starts = bins.model.bin_indptr[:-1][occupied]

    def total(values: np.ndarray) -> np.ndarray:
        # Reuse the grouped membership for pairwise reduction of small
        # contributions beside a particle many orders of magnitude heavier.
        if bins is None:
            summed = np.array([np.sum(values)])
        else:
            summed = np.zeros(size)
            summed[occupied] = np.add.reduceat(values[order], starts)
        if not np.isfinite(summed).all():
            raise ValueError("Element totals and weights must be finite.")
        return summed

    mx, my = total(mass * x), total(mass * y)
    wx, wy = (mx, my) if params.weight_field == "mass" else (total(weights * x), total(weights * y))
    ax, ay = (
        params.atomic_masses
        if params.atomic_masses is not None
        else (_ATOMIC_MASSES[params.numerator], _ATOMIC_MASSES[params.denominator])
    )
    ratio = np.full(size, np.nan)
    np.divide(wx, wy, out=ratio, where=wy > 0)
    ratio *= ay / ax
    logarithm = np.full(size, np.nan)
    np.log10(ratio, out=logarithm, where=ratio > 0)
    row = 0 if bins is None else slice(None)
    result: dict[str, Any] = {
        "count": count[row],
        "numerator_mass": SimArray(mx[row], "Msol"),
        "denominator_mass": SimArray(my[row], "Msol"),
        "weight": SimArray(total(weights)[row], weight_units),
        "number_ratio": ratio[row],
        "log_abundance": logarithm[row] + 12,
    }
    if params.solar_ratio is not None:
        result["relative_abundance"] = logarithm[row] - np.log10(params.solar_ratio)
    if params.source_fields:
        sources = _source_budget(sim, params, mass, x, total)
        result["source_mass"] = {key: SimArray(values[row], "Msol") for key, values in sources.items()}
        result["source_fraction"] = {
            key: np.divide(values, mx, out=np.full(size, np.nan), where=mx > 0)[row] for key, values in sources.items()
        }
    if bins is not None:
        context = sim.conversion_context()
        result["profile_definition"] = {
            "radius": bins.axes[0].prop,
            "include_rightmost": bins.axes[0].include_rightmost,
            "numerator": params.numerator,
            "denominator": params.denominator,
            "atomic_masses": (float(ax), float(ay)),
            "solar_ratio": params.solar_ratio,
            "weight_field": params.weight_field,
            "source_fields": params.source_fields,
        }
        lower: SimArray = bins.mins
        upper: SimArray = bins.maxs
        result["r_min"] = lower.in_units("kpc", **context)
        result["r_max"] = upper.in_units("kpc", **context)
    return result
