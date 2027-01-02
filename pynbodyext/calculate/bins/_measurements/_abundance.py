"""Mass budgets, abundance ratios and gradients of physical radial profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.kernels.abundance import atomic_masses
from pynbodyext.util._particle_fields import gas_scalar, scalar_weights

from ._radial import _radial_groups
from ._shared import grouped

if TYPE_CHECKING:
    from collections.abc import Callable

    from pynbody.snapshot import SimSnap

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


def _count(sim: SimSnap, bins: ParticleInputs | None) -> np.ndarray:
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
    atomic_masses(settings.numerator, settings.denominator, settings.atomic_masses)
    if settings.solar_ratio is not None:
        if np.ma.is_masked(settings.solar_ratio):
            raise ValueError("solar_ratio cannot be masked.")
        value = np.asarray(settings.solar_ratio)
        if value.shape != () or value.dtype.kind not in "iuf" or not 0 < value < np.inf:
            raise ValueError("solar_ratio must be a finite positive number ratio.")


@dataclass(frozen=True)
class Budget:
    """Canonical, hashable settings shared by the stellar column and particle adapters."""

    numerator: str
    denominator: str
    atomic_masses: tuple[float, float] | None
    solar_ratio: float | None
    weight_field: str
    source_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        validate(self)
        if self.atomic_masses is not None:
            object.__setattr__(self, "atomic_masses", tuple(map(float, self.atomic_masses)))
        if self.solar_ratio is not None:
            object.__setattr__(self, "solar_ratio", float(self.solar_ratio))


def budget(sim: SimSnap, bins: ParticleInputs, params: Budget) -> dict[str, Any]:
    return grouped(sim, bins, measure, params)


def measure(sim: SimSnap, bins: ParticleInputs | None, params: Any) -> dict[str, Any]:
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
    ax, ay = atomic_masses(params.numerator, params.denominator, params.atomic_masses)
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
