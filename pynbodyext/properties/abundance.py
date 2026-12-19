"""Chemical abundance ratios of selected particles and physical radial gradients."""

from collections.abc import Callable
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PropertyBase

from ._gas import gas_scalar
from .spin import _radial_groups

__all__ = ["AbundanceProfile"]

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


def _gradient(result: dict[str, Any], fit_range: tuple[float, float] | None) -> None:
    radius = (np.asarray(result["r_min"], dtype=float) + np.asarray(result["r_max"], dtype=float)) / 2
    logarithm = result["log_abundance"]
    use = np.isfinite(logarithm)
    if fit_range is not None:
        use &= (radius >= fit_range[0]) & (radius <= fit_range[1])
    result["fit_count"] = int(use.sum())
    slope = float("nan")
    if result["fit_count"] > 1:
        x, y = radius[use], logarithm[use]
        dx = x - x.mean()
        # Center before taking products to avoid subtracting large raw moments.
        ss = dx @ dx
        if ss > 0:
            slope = float((dx @ (y - y.mean())) / ss)
    result["gradient_dex_per_kpc"] = slope


@PropertyBase.dataclass
class AbundanceProfile(PropertyBase[dict[str, Any]]):
    """Measure mass budgets and an elemental number ratio on the current view.

    numerator and denominator name particle mass-fraction fields X and Y.
    Atomic masses in u default to H 1.008, He 4.003, C 12.011, N 14.007,
    O 15.999, Ne 20.180, Mg 24.305, Si 28.085, S 32.06, Ca 40.078 and
    Fe 55.845. For other field names specify atomic_masses=(A_X, A_Y).
    Supply a positive solar *number* ratio to also measure [X/Y].

    The number ratio is sum(w X) / sum(w Y) times A_Y / A_X. Weights w
    default to mass and may be replaced by another nonnegative field such
    as a star formation rate. numerator_mass and denominator_mass always
    sum the actual element masses in Msol. The ratio is zero for absent X
    with positive Y and NaN for zero weighted Y. log_abundance is 12 plus
    log10 of the ratio and relative_abundance subtracts log10(solar_ratio)
    from log10 of the ratio. Both logs are NaN at zero.

    Optional source_fields name disjoint contributions to X, each expressed
    as a fraction of total particle mass, e.g. ("O_II", "O_Ia"). They may
    account for only part of X. Their sum on each particle must not exceed
    X beyond rounding in the input fields and float64 accumulation.
    source_mass (Msol) and source_fraction are keyed by source field.
    Each fraction divides by the actual mass of X regardless of weight_field
    and is NaN where the element mass is zero.

    Supply bins=Bin1D("r", ...) or Bin1D("rxy", ...) for a profile instead
    of integrated values. Use explicit edges in the current radial units.
    The gradient fits log abundance against physical bin midpoints, with
    equal weight per finite bin and optional inclusive fit_range_kpc.
    Fewer than two distinct valid midpoints give a NaN slope.
    """

    signature_name = "pynbodyext.properties.AbundanceProfile"

    numerator: str
    denominator: str
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)
    atomic_masses: tuple[float, float] | None = Param.static(default=None, kw_only=True)
    solar_ratio: float | None = Param.static(default=None, kw_only=True)
    weight_field: str = Param.static(default="mass", kw_only=True)
    source_fields: tuple[str, ...] = Param.static(default=(), kw_only=True)
    fit_range_kpc: tuple[float, float] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if any(
            not isinstance(field, str) or not field.strip()
            for field in (self.numerator, self.denominator, self.weight_field)
        ):
            raise ValueError("Element and weight fields require nonempty names.")
        if (
            not isinstance(self.source_fields, tuple)
            or any(not isinstance(name, str) or not name.strip() for name in self.source_fields)
            or len(set(self.source_fields)) != len(self.source_fields)
            or {self.numerator, self.denominator}.intersection(self.source_fields)
        ):
            raise ValueError("source_fields must be a tuple of distinct field names separate from both elements.")
        if self.atomic_masses is None:
            if self.numerator not in _ATOMIC_MASSES or self.denominator not in _ATOMIC_MASSES:
                raise ValueError("Supply atomic_masses for nonstandard element names.")
        elif min(_pair(self.atomic_masses, "atomic_masses")) <= 0:
            raise ValueError("atomic_masses must be positive.")
        if self.solar_ratio is not None:
            value = np.asarray(self.solar_ratio)
            if value.shape != () or value.dtype.kind not in "iuf" or not 0 < value < np.inf:
                raise ValueError("solar_ratio must be a finite positive number ratio.")
        if self.fit_range_kpc is not None:
            low, high = _pair(self.fit_range_kpc, "fit_range_kpc")
            if self.bins is None or not 0 <= low < high:
                raise ValueError("fit_range_kpc requires bins and increasing nonnegative bounds.")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to AbundanceProfile or its Pipeline instead of bins.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        x = gas_scalar(sim, params.numerator, "1")
        y = gas_scalar(sim, params.denominator, "1")
        if np.any(x > 1) or np.any(y > 1):
            raise ValueError("Each element mass fraction must be between zero and one.")
        mass = gas_scalar(sim, "mass", "Msol")
        if params.weight_field == "mass":
            weights, weight_units = mass, units.Unit("Msol")
        else:
            with sim.lazy_derive_off:
                field = sim[params.weight_field]
            weight_units = field.units if units.has_unit(field) else units.Unit("1")
            weights = gas_scalar(sim, params.weight_field, weight_units)
        bins = params.bins
        count = _count(sim, bins)
        size = count.size
        if bins is not None:
            order = bins.model.bin_data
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
                key: np.divide(values, mx, out=np.full(size, np.nan), where=mx > 0)[row]
                for key, values in sources.items()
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
            result["r_min"] = bins.mins.in_units("kpc", **context)
            result["r_max"] = bins.maxs.in_units("kpc", **context)
            _gradient(result, params.fit_range_kpc)
        return result
