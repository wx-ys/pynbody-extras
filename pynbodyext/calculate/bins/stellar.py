"""Scalar spin and chemical budget curves, and analyses of detached profiles."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public query annotations
from dataclasses import asdict, dataclass
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - public spin annotation
from pynbody.array import SimArray

from ._measurements import _abundance, _spin
from .arrays import BinsArray
from .extensions import BinQuery, derived
from .profiles import AbundanceGradientResult as AbundanceGradientResult, ProfileData, ProfilePost

if TYPE_CHECKING:
    from collections.abc import Callable

    from .result import BinNDResult


_NORTH = (0.0, 0.0, 1.0)
_MOMENTUM = tuple(f"spin_angular_momentum_{axis}" for axis in "xyz")
_VECTORS = ("angular_momentum", "specific_angular_momentum")
_SPIN_COLUMNS = ("count", "mass", *(f"{name}_{axis}" for name in _VECTORS for axis in "xyz"))


@dataclass(frozen=True)
class SpinQueries:
    """Angular momenta in the current frame. Only angle and retrograde fraction use the reference."""

    count: BinQuery[BinsArray]
    mass: BinQuery[BinsArray]
    angular_momentum_x: BinQuery[BinsArray]
    angular_momentum_y: BinQuery[BinsArray]
    angular_momentum_z: BinQuery[BinsArray]
    specific_angular_momentum_x: BinQuery[BinsArray]
    specific_angular_momentum_y: BinQuery[BinsArray]
    specific_angular_momentum_z: BinQuery[BinsArray]
    angle_deg: BinQuery[BinsArray]
    retrograde_fraction: BinQuery[BinsArray]


def _reference(vector: ArrayLike) -> tuple[float, float, float]:
    x, y, z = _spin._direction(vector)
    return float(x), float(y), float(z)


def spin(reference: ArrayLike = _NORTH) -> SpinQueries:
    """Select angular momentum components on r or rxy shells.

    Use ``grid.gas[grid.queries.spin(reference=(0, 0, 1)).angle_deg]`` for
    the gas spin angle to +z. Only negative projected particle spins count
    towards the retrograde mass fraction. Supply a vector in the current frame.
    """
    direction = _reference(reference)
    return SpinQueries(
        **{key: _spin_column(key)() for key in _SPIN_COLUMNS},
        angle_deg=_spin_column("angle_deg")(reference=direction),
        retrograde_fraction=_spin_column("retrograde_fraction")(reference=direction),
    )


def _moments(bins: BinNDResult, reference: tuple[float, float, float] = _NORTH) -> dict[str, Any]:
    return bins.queries.group(("spin", reference), lambda: _spin.measure(bins.sim, bins, reference))


@cache
def _spin_column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    if key == "angle_deg":
        return derived(name="spin_angle_deg", version=1, ndim=1, axis=("r", "rxy"), requires=_MOMENTUM)(_spin_angle)
    if key == "retrograde_fraction":
        return derived(
            name="spin_retrograde_fraction",
            version=1,
            ndim=1,
            axis=("r", "rxy"),
            particles=("pos", "vel", "mass"),
            raw=True,
        )(_retrograde)

    @derived(name=f"spin_{key}", version=1, ndim=1, axis=("r", "rxy"), particles=("pos", "vel", "mass"), raw=True)
    def column(bins: BinNDResult) -> np.ndarray:
        values = _moments(bins)
        vector, _, component = key.rpartition("_")
        if vector in _VECTORS:
            return values[vector][:, "xyz".index(component)]
        return values[key]

    return column


def _from_components(columns: Any, reference: ArrayLike, **context: float) -> SimArray:
    # A detached profile can contain individually converted display columns.
    vectors = np.column_stack([np.asarray(columns[key].in_units("Msol kpc km s^-1", **context)) for key in _MOMENTUM])
    return SimArray(_spin.angles(vectors, _spin._direction(reference)), "deg")


def _spin_angle(columns: Any, *, reference: tuple[float, float, float] = _NORTH) -> SimArray:
    return _from_components(columns, reference)


def _retrograde(bins: BinNDResult, *, reference: tuple[float, float, float] = _NORTH) -> np.ndarray:
    return _moments(bins, reference)["retrograde_fraction"]


@dataclass(frozen=True)
class SpinAngle(ProfilePost[SimArray], name="spin_angle", requires=_MOMENTUM, axis=("r", "rxy")):
    """Compare binned angular momentum with a fixed reference direction.

    Parameters
    ----------
    reference : array-like, default (0, 0, 1)
        Finite nonzero xyz vector in the angular momentum frame.

    Returns
    -------
    SimArray
        Applying to an aligned radial profile returns one angle in degrees per
        bin.

    See Also
    --------
    ProfileData : Retain all three components in one profile.

    Notes
    -----
    Use the three spin_angular_momentum components measured in a common centred
    position and velocity frame. For angular momentum L and reference vector n,
    cos(theta) = (L dot n) / (|L| |n|). The angle runs from 0 to 180 degrees.
    A vanishing angular momentum gives NaN. Only the saved components are needed
    when changing the reference direction.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. All particles move along +z at 1 km/s.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.stellar import SpinAngle
    >>> from pynbodyext.calculate import Bin1D
    >>> rings = Bin1D("rxy", edges=[0, 1, 2])
    >>> angles = rings(sim).profile.apply(SpinAngle())
    >>> np.testing.assert_allclose(angles.in_units("deg"), [90, 90])
    """

    reference: ArrayLike = _NORTH

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference", _reference(self.reference))

    def process(self, value: ProfileData) -> SimArray:
        """Measure each bin's angular momentum angle to the reference direction in degrees."""
        return _from_components(value.columns, self.reference, **value.context)


_CHEM_COLUMNS = (
    "count",
    "numerator_mass",
    "denominator_mass",
    "weight",
    "number_ratio",
    "log_abundance",
    "relative_abundance",
)
_SOURCES = ("source_mass", "source_fraction")
_LOG_FIELDS = {"log_abundance": "abundance_log", "relative_abundance": "abundance_relative"}


@dataclass(frozen=True)
class AbundanceQueries:
    """One chemical budget with optional solar normalization and enrichment channels."""

    count: BinQuery[BinsArray]
    numerator_mass: BinQuery[BinsArray]
    denominator_mass: BinQuery[BinsArray]
    weight: BinQuery[BinsArray]
    number_ratio: BinQuery[BinsArray]
    log_abundance: BinQuery[BinsArray]
    relative_abundance: BinQuery[BinsArray]
    source_mass: Mapping[str, BinQuery[BinsArray]]
    source_fraction: Mapping[str, BinQuery[BinsArray]]


@dataclass(frozen=True)
class _Budget:
    numerator: str
    denominator: str
    atomic_masses: tuple[float, float] | None
    solar_ratio: float | None
    weight_field: str
    source_fields: tuple[str, ...]

    def __post_init__(self) -> None:
        _abundance.validate(self)
        if self.atomic_masses is not None:
            object.__setattr__(self, "atomic_masses", tuple(map(float, self.atomic_masses)))
        if self.solar_ratio is not None:
            object.__setattr__(self, "solar_ratio", float(self.solar_ratio))


def abundance(
    numerator: str,
    denominator: str,
    *,
    atomic_masses: tuple[float, float] | None = None,
    solar_ratio: float | None = None,
    weight_field: str = "mass",
    source_fields: tuple[str, ...] = (),
) -> AbundanceQueries:
    """Select a number ratio and its constituent element budgets on r or rxy shells.

    Use ``chem = grid.queries.abundance("O", "H")`` and
    ``grid.gas[chem.log_abundance]`` for 12 + log10(O/H). The ratio uses
    weighted totals of mass fractions and the specified atomic masses.
    Relative abundance requires a solar number ratio. Enrichment fractions
    such as ``chem.source_fraction["O_II"]`` always use actual element mass.
    """
    params = asdict(_Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields))

    def sources(key: str) -> Mapping[str, BinQuery[BinsArray]]:
        return MappingProxyType({field: _chemical_column(key)(source=field, **params) for field in source_fields})

    return AbundanceQueries(
        **{key: _chemical_column(key)(**params) for key in _CHEM_COLUMNS},
        source_mass=sources("source_mass"),
        source_fraction=sources("source_fraction"),
    )


@cache
def _chemical_column(key: str) -> Callable[..., BinQuery[BinsArray]]:
    @derived(
        name=_LOG_FIELDS.get(key, f"abundance_{key}"),
        version=1,
        ndim=1,
        axis=("r", "rxy"),
        particles=("mass",),
        raw=True,
        hidden=True,
    )
    def column(
        bins: BinNDResult,
        *,
        numerator: str = "",
        denominator: str = "",
        atomic_masses: tuple[float, float] | None = None,
        solar_ratio: float | None = None,
        weight_field: str = "mass",
        source_fields: tuple[str, ...] = (),
        source: str | None = None,
    ) -> BinsArray:
        params = _Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields)
        if key == "relative_abundance" and solar_ratio is None:
            raise ValueError("Relative abundance requires a solar_ratio.")
        if (key in _SOURCES and source not in source_fields) or (key not in _SOURCES and source is not None):
            raise ValueError("Select an enrichment channel from source_fields for each source column.")
        values = bins.queries.group(("abundance", params), lambda: _abundance.measure(bins.sim, bins, params))
        field = values[key] if source is None else values[key][source]
        return BinsArray(bins, field, provenance={"profile_definition": values["profile_definition"]})

    return column


@dataclass(frozen=True)
class AbundanceGradient(ProfilePost[AbundanceGradientResult], name="abundance_gradient", axis=("r", "rxy")):
    """Fit a radial logarithmic abundance slope in dex per physical kpc.

    Parameters
    ----------
    fit_range_kpc : pair of float, optional
        Inclusive, increasing nonnegative midpoint limits in kpc. Omit to use
        the full curve.

    Returns
    -------
    AbundanceGradientResult
        Applying to a measured profile yields fit_count and gradient_dex_per_kpc.

    See Also
    --------
    AbundanceGradientResult : Check the number of contributing bins.

    Notes
    -----
    Use a single log_abundance or relative_abundance field from r or rxy bins. The
    stored provenance distinguishes logarithms from linear ratios. Fit finite
    midpoints with equal weights. For physical radii r and log abundances y,
    the fitted slope is sum((r - mean(r)) (y - mean(y))) / sum((r - mean(r))²).
    A constant solar reference shifts the intercept without changing the slope.
    Fewer than two usable points give NaN.

    Examples
    --------
    Use a stellar snapshot sim at x = [0.25, 0.75, 1.5] kpc with y = z = 0.5 kpc
    and masses [1, 3, 5] Msol. Set oxygen mass fractions [0.01, 0.01, 0.1] and
    hydrogen mass fraction 0.5.

    >>> import numpy as np
    >>> from pynbodyext.calculate.bins.stellar import AbundanceGradient
    >>> from pynbodyext.calculate import Bin1D
    >>> rings = Bin1D("rxy", edges=[0, 1, 2])
    >>> query = rings.queries.abundance("O", "H")
    >>> profile = rings(sim)[query.log_abundance].profile
    >>> fit = AbundanceGradient().apply(profile)
    >>> np.testing.assert_allclose(fit.gradient_dex_per_kpc, 1)
    """

    fit_range_kpc: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _abundance.validate_fit_range(self.fit_range_kpc)

    def process(self, value: ProfileData) -> AbundanceGradientResult:
        """Fit a logarithmic abundance gradient in dex per physical kpc over the selected radii."""
        logarithm = np.asarray(value.y)
        key = next(iter(value.columns))
        recipe = value.provenance[key].get("bin_query")
        if not recipe or recipe[1] not in _LOG_FIELDS.values():
            raise ValueError("Select a log_abundance or relative_abundance curve for a gradient in dex per kpc.")
        lower = value.lower.in_units("kpc", **value.context)
        upper = value.upper.in_units("kpc", **value.context)
        return AbundanceGradientResult(_abundance.gradient(lower, upper, logarithm, self.fit_range_kpc))


@cache
def register() -> None:
    """Register each scalar component once, keeping element-specific names out of completion."""
    for key in (*_SPIN_COLUMNS, "angle_deg", "retrograde_fraction"):
        _spin_column(key)
    for key in (*_CHEM_COLUMNS, *_SOURCES):
        _chemical_column(key)
