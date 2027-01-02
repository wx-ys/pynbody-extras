"""Atomic masses and gradients of measured logarithmic abundance profiles."""

from types import MappingProxyType
from typing import Any

import numpy as np

from pynbodyext.kernels.fitting import linear_fit
from pynbodyext.util.arrays import boundary_values

# Adopted relative atomic masses. For other element fields or a different
# abundance scale pass both masses explicitly as part of the recipe.
ATOMIC_MASSES = MappingProxyType(
    {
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
)


def _pair(values: Any, name: str) -> tuple[float, float]:
    pair = np.asarray(boundary_values(values, name))
    if pair.shape != (2,) or pair.dtype.kind not in "iuf" or not np.isfinite(pair).all():
        raise ValueError(f"{name} must contain two finite real values.")
    return float(pair[0]), float(pair[1])


def atomic_masses(numerator: str, denominator: str, override: tuple[float, float] | None) -> tuple[float, float]:
    """Resolve both element masses from a single scale, preserving explicit recipe values."""
    if override is not None:
        pair = _pair(override, "atomic_masses")
        if min(pair) <= 0:
            raise ValueError("atomic_masses must be positive.")
        return pair
    try:
        return ATOMIC_MASSES[numerator], ATOMIC_MASSES[denominator]
    except KeyError as exc:
        raise ValueError("Supply atomic_masses for nonstandard element names.") from exc


def check_composition(fractions: dict[str, np.ndarray], precision: dict[str, float]) -> None:
    """Check disjoint per-particle mass fractions before aggregation.

    Each field has a relative precision from its source dtype. Use an
    absolute error budget only where the reference is exactly one.
    """

    def total(*names: str) -> tuple[np.ndarray, np.ndarray]:
        values = np.zeros_like(fractions["hydrogen"])
        error = np.zeros_like(values)
        for name in names:
            column = fractions[name]
            values += column
            error += column * precision[name]
        return values, error + len(names) * np.finfo(float).eps * values

    if "metal" in fractions:
        measured, error = total("iron", "oxygen")
        metal = fractions["metal"]
        if np.any(measured - metal > error + metal * precision["metal"]):
            raise ValueError("Fe + O cannot exceed total metallicity on a particle.")
        combined, tolerance = total("hydrogen", "metal")
    else:
        combined, tolerance = total("hydrogen", "iron", "oxygen")
    if np.any(combined - 1.0 > tolerance):
        raise ValueError("H plus metals cannot exceed one on a particle.")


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
