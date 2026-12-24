"""Radial abundances and stellar age distributions from elemental mass fractions."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import CalcRuntime, Param, PropertyBase
from pynbodyext.calculate.bins._measurements._radial import _ratio
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for
from pynbodyext.properties._axes import freeze_axis
from pynbodyext.properties._gas import gas_scalar
from pynbodyext.properties.gas.star_formation import _axis, _check_names, _population

from .abundance import _ATOMIC_MASSES

__all__ = ["ChemicalEvolution"]


def _slope(radius: np.ndarray, abundance: np.ndarray, mass: np.ndarray) -> SimArray:
    """Mass-weighted least-squares slope of particle log abundances in dex/kpc."""
    valid = (mass > 0) & np.isfinite(abundance)
    x, y, weight = radius[valid], abundance[valid], mass[valid]
    if not x.size or np.ptp(x) == 0:
        return SimArray(np.nan, "kpc^-1")
    dx = x - np.average(x, weights=weight)
    dy = y - np.average(y, weights=weight)
    return SimArray(np.dot(weight * dx, dy) / np.dot(weight * dx, dx), "kpc^-1")


def _profile(
    group: np.ndarray, size: int, mass: np.ndarray, fractions: dict[str, np.ndarray], abundances: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Accumulate linear metal budgets and separate means of logarithmic ratios."""
    inside = group >= 0

    def total(values: np.ndarray, mask: np.ndarray = inside) -> np.ndarray:
        return np.bincount(group[mask], weights=values[mask], minlength=size).astype(float, copy=False)

    weights = total(mass)
    result: dict[str, np.ndarray] = {
        "count": np.bincount(group[inside], minlength=size),
        "mass": SimArray(weights, "Msol"),
    }
    for element, fraction in fractions.items():
        budget = total(mass * fraction)
        result[f"{element}_mass"] = SimArray(budget, "Msol")
        if element == "metal":
            result["metallicity"] = _ratio(budget, weights)
    for name, values in abundances.items():
        valid = inside & np.isfinite(values)
        result[f"{name}_count"] = np.bincount(group[valid], minlength=size)
        result[name] = _ratio(total(mass * values, valid), total(mass, valid))
    return result


@PropertyBase.dataclass
class ChemicalEvolution(PropertyBase[dict[str, Any]]):
    """Measure a stellar or gas population in its present spatial aperture.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing radial bounds, bare lengths in kpc.
    family : {"star", "gas"}, keyword-only, default star
        Tracer family in the current selection.
    cylindrical : bool, keyword-only, default True
        Use projected xy radii instead of spherical distance.
    age_edges : sequence, keyword-only, optional
        Optional stellar age bins in Gyr.
    now : time, keyword-only, optional
        Reference time in Gyr, snapshot time if omitted.
    time_field : str, keyword-only, default tform
        Stellar formation time field.
    mass_field : str, keyword-only, default mass
        Particle mass field in physical mass units.
    hydrogen_field : str, keyword-only, default H
        Hydrogen mass fraction.
    iron_field : str, keyword-only, default Fe
        Iron mass fraction.
    oxygen_field : str, keyword-only, default O
        Oxygen mass fraction.
    metallicity_field : str, keyword-only, optional
        Total metal mass fraction.
    solar_fe_h : float, keyword-only, default 0.0017519582929772137
        Solar iron to hydrogen mass ratio.
    solar_o_fe : float, keyword-only, default 4.437195288025922
        Solar oxygen to iron mass ratio.

    Returns
    -------
    dict
        ``.run(sim).value`` contains mass and element budgets per radial bin, fe_h
        and o_fe in dex, gradients in dex/kpc and optionally age_profile.

    See Also
    --------
    AbundanceProfile : Measure a ratio of weighted element sums.

    Notes
    -----
    Use cylindrical radii in the current xy plane or cylindrical=False for
    spherical radii. Bare radial_edges are kpc. Both radial_edges and the
    optional age_edges (Gyr) include their final right edge.

    Supply H, Fe, O and optionally a total metallicity as mass fractions.
    The default solar *mass* ratios use log epsilon(H, Fe, O) = (12, 7.50,
    8.69) and atomic masses (1.008, 55.845, 15.999). Each bracket abundance
    is log10 of a particle mass ratio relative to its solar mass ratio.
    fe_h and o_fe are mass-weighted means in dex. A zero fraction excludes
    only the affected logarithms, with coverage given by fe_h_count and
    o_fe_count. All particles contribute to linear mass budgets in Msol.
    Supplying metallicity_field adds metal_mass and the linear mean
    metallicity. Gradients fit individual log abundances (including log10 Z
    when available) versus radius with mass weights and a free intercept.
    Their unit is dex/kpc, stored as inverse kpc. Undefined fits and means
    are NaN. Empty bins have zero mass.

    For stars, age_edges requests an additional age_profile over the same
    radial aperture. As in StarFormationHistory, now defaults to snapshot
    time. Negative birth times are excluded from both profiles in this
    mode. Without age_edges the selection is used without reading birth
    times. The default weight is present mass in both profiles.

    Examples
    --------
    Use gas within 2 kpc with H, Fe and O fractions. Set Fe to 0.001 for a total gas
    mass of 6e7 Msol.

    >>> from pynbodyext.properties import ChemicalEvolution
    >>> import numpy as np
    >>> out = ChemicalEvolution([0, 2], family="gas")(gas)
    >>> assert np.isclose(out["iron_mass"][0], 6e4)
    """

    signature_name = "pynbodyext.properties.ChemicalEvolution"

    radial_edges: Param[Any] = Param(target_units="kpc")
    family: str = Param.static(default="star", kw_only=True)
    cylindrical: bool = Param.static(default=True, kw_only=True)
    age_edges: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)
    now: Param[Any] = Param(default=None, target_units="Gyr", kw_only=True)
    time_field: str = Param.static(default="tform", kw_only=True)
    mass_field: str = Param.static(default="mass", kw_only=True)
    hydrogen_field: str = Param.static(default="H", kw_only=True)
    iron_field: str = Param.static(default="Fe", kw_only=True)
    oxygen_field: str = Param.static(default="O", kw_only=True)
    metallicity_field: str | None = Param.static(default=None, kw_only=True)
    solar_fe_h: float = Param.static(
        default=10 ** (7.50 - 12) * _ATOMIC_MASSES["Fe"] / _ATOMIC_MASSES["H"], kw_only=True
    )
    solar_o_fe: float = Param.static(
        default=10 ** (8.69 - 7.50) * _ATOMIC_MASSES["O"] / _ATOMIC_MASSES["Fe"], kw_only=True
    )

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges")
        freeze_axis(self, "age_edges")
        if self.family not in ("star", "gas") or not isinstance(self.cylindrical, bool):
            raise ValueError("Use family='star' or 'gas' and a boolean cylindrical setting.")
        if self.age_edges is not None and self.family != "star":
            raise ValueError("age_edges requires the star family.")
        if self.now is not None and self.age_edges is None:
            raise ValueError("Supply age_edges when specifying now.")
        _check_names(self.time_field, self.mass_field, self.hydrogen_field, self.iron_field, self.oxygen_field)
        if self.metallicity_field is not None:
            _check_names(self.metallicity_field)
        for ratio in (self.solar_fe_h, self.solar_o_fe):
            if np.ndim(ratio) or np.asarray(ratio).dtype.kind not in "iuf" or not 0 < ratio < np.inf:
                raise ValueError("Solar mass ratios must be finite and positive.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual age boundaries in Gyr and radial boundaries in kpc."""
        values = super().resolve_params(runtime)
        for name, target in (("age_edges", "Gyr"), ("radial_edges", "kpc")):
            if isinstance(values[name], (list, tuple)):
                resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", name))
                values[name] = [resolve_value_for(resolver, edge, target_units=target) for edge in values[name]]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Compute radial element budgets and abundance gradients with optional stellar age bins."""
        pop = sim.star if params.family == "star" else sim.gas
        radial = _axis("radial_edges", params.radial_edges)
        coordinate = "rxy" if params.cylindrical else "r"
        radius = np.asarray(pop[coordinate].in_units("kpc"), dtype=float) if len(pop) else np.empty(0)
        if not np.isfinite(radius).all():
            raise ValueError("Particle radii must be finite.")
        ring, inside = radial.assign(radius)
        result: dict[str, Any] = {"radial_edges": SimArray(radial.edges, "kpc")}
        if params.age_edges is not None:
            age = _axis("age_edges", params.age_edges)
            now, birth, mass = _population(pop, params)
            inside &= birth >= 0
            # Compare in formation time. Subtracting two late cosmic times
            # can shift a young age by many ULPs at a histogram edge.
            lower = np.nextafter(age.mins - now, -np.inf)
            age_bin = np.searchsorted(lower, -birth, side="right") - 1
            age_bin[birth < np.nextafter(now - age.maxs[-1], -np.inf)] = -1
            result.update(age_edges=SimArray(age.edges, "Gyr"), now=SimArray(now, "Gyr"))
        else:
            mass = gas_scalar(pop, params.mass_field, "Msol") if len(pop) else np.empty(0)

        def fraction(field: str) -> np.ndarray:
            values = gas_scalar(pop, field, "1") if len(pop) else np.empty(0)
            if np.any(values > 1):
                raise ValueError(f"{field} must be a mass fraction in [0, 1].")
            return values[inside]

        radius, mass = radius[inside], mass[inside]
        fractions = {
            "hydrogen": fraction(params.hydrogen_field),
            "iron": fraction(params.iron_field),
            "oxygen": fraction(params.oxygen_field),
        }
        if params.metallicity_field is not None:
            fractions["metal"] = fraction(params.metallicity_field)
        logs = {key: np.log10(x, where=x > 0, out=np.full_like(x, np.nan)) for key, x in fractions.items()}
        abundances = {
            "fe_h": logs["iron"] - logs["hydrogen"] - np.log10(params.solar_fe_h),
            "o_fe": logs["oxygen"] - logs["iron"] - np.log10(params.solar_o_fe),
        }
        result.update(_profile(ring[inside], radial.nbins, mass, fractions, abundances))
        if params.age_edges is not None:
            result["age_profile"] = _profile(age_bin[inside], age.nbins, mass, fractions, abundances)
        for key, values in abundances.items():
            result[f"{key}_gradient"] = _slope(radius, values, mass)
        if "metal" in logs:
            result["metallicity_gradient"] = _slope(radius, logs["metal"], mass)
        return result
