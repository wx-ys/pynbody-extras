"""Radial abundances and stellar age distributions from elemental mass fractions."""

from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.nodes.sequences import freeze_axis, resolve_sequence
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import stellar_axis
from pynbodyext.kernels.abundance import ATOMIC_MASSES, check_composition
from pynbodyext.util._particle_fields import _ratio, check_field_names as _check_names, gas_scalar, profile_radii
from pynbodyext.util._stellar_inputs import _population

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

    Supply disjoint H, Fe and O mass fractions of the same parent mass.
    With total metallicity Z require Fe + O <= Z and H + Z <= 1 on each
    particle. Otherwise require H + Fe + O <= 1. Unmeasured metals are allowed.
    The default solar *mass* ratios use log epsilon(H, Fe, O) = (12, 7.50,
    8.69) and atomic masses (1.008, 55.845, 15.999). Each bracket abundance
    is log10 of a particle mass ratio relative to its solar mass ratio.
    fe_h and o_fe are mass-weighted means in dex. A zero fraction excludes
    only the affected logarithms, with coverage given by fe_h_count and
    o_fe_count. All particles contribute to linear mass budgets in Msol.
    Use distinct field names for H, Fe, O and optional total metallicity.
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
    signature_version = 4

    radial_edges: Param[Any]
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
    solar_fe_h: float = Param.static(default=10 ** (7.50 - 12) * ATOMIC_MASSES["Fe"] / ATOMIC_MASSES["H"], kw_only=True)
    solar_o_fe: float = Param.static(
        default=10 ** (8.69 - 7.50) * ATOMIC_MASSES["O"] / ATOMIC_MASSES["Fe"], kw_only=True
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
        composition = [self.hydrogen_field, self.iron_field, self.oxygen_field]
        if self.metallicity_field is not None:
            composition.append(self.metallicity_field)
        _check_names(self.time_field, self.mass_field, *composition)
        if len(set(composition)) != len(composition):
            raise ValueError("Element fractions and total metallicity require distinct field names.")
        for ratio in (self.solar_fe_h, self.solar_o_fe):
            if (
                np.ma.is_masked(ratio)
                or np.ndim(ratio)
                or np.asarray(ratio).dtype.kind not in "iuf"
                or not 0 < ratio < np.inf
            ):
                raise ValueError("Solar mass ratios must be finite and positive.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve individual age boundaries in Gyr and radial boundaries in kpc."""
        values = super().resolve_params(runtime)
        resolve_sequence(runtime, values, "age_edges", "Gyr")
        resolve_sequence(runtime, values, "radial_edges", "kpc", deferred="float64")
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Compute radial element budgets and abundance gradients with optional stellar age bins."""
        pop = sim.star if params.family == "star" else sim.gas
        radial = stellar_axis("radial_edges", params.radial_edges)
        radius = profile_radii(pop, projected=params.cylindrical)
        ring, inside = radial.assign(radius)
        result: dict[str, Any] = {"radial_edges": SimArray(radial.edges, "kpc")}
        if params.age_edges is not None:
            age = stellar_axis("age_edges", params.age_edges)
            now, birth, mass = _population(pop, params.now, params.time_field, params.mass_field).in_msol()
            inside &= birth >= 0
            # Compare in formation time. Subtracting two late cosmic times
            # can shift a young age by many ULPs at a histogram edge.
            lower = np.nextafter(age.mins - now, -np.inf)
            age_bin = np.searchsorted(lower, -birth, side="right") - 1
            age_bin[birth < np.nextafter(now - age.maxs[-1], -np.inf)] = -1
            result.update(age_edges=SimArray(age.edges, "Gyr"), now=SimArray(now, "Gyr"))
        else:
            mass = gas_scalar(pop, params.mass_field, "Msol") if len(pop) else np.empty(0)

        names = {"hydrogen": params.hydrogen_field, "iron": params.iron_field, "oxygen": params.oxygen_field}
        if params.metallicity_field is not None:
            names["metal"] = params.metallicity_field
        fractions = {}
        precision = {}
        for key, name in names.items():
            values = gas_scalar(pop, name, "1") if len(pop) else np.empty(0)
            if np.any(values > 1):
                raise ValueError(f"{name} must be a mass fraction in [0, 1].")
            fractions[key] = values
            dtype = pop[name].dtype if len(pop) else values.dtype
            precision[key] = float(np.finfo(dtype).eps / 2) if dtype.kind == "f" else 0.0
        check_composition(fractions, precision)
        fractions = {key: values[inside] for key, values in fractions.items()}
        radius, mass = radius[inside], mass[inside]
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
