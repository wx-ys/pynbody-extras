"""Versioned angular momenta and chemical budgets on radial grids."""

from __future__ import annotations

from collections.abc import Mapping  # noqa: TC003 - public query annotations
from dataclasses import asdict, dataclass, field
from functools import cache
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from numpy.typing import ArrayLike  # noqa: TC002 - public spin annotation

from pynbodyext.calculate.bins._adapters.stellar import _LOG_FIELDS, _MOMENTUM, _NORTH, _from_components, _reference
from pynbodyext.calculate.bins._column_docs import ColumnGroup, column_metadata
from pynbodyext.calculate.bins._measurements import _abundance, _spin
from pynbodyext.calculate.bins._particle_inputs import ParticleColumn, particle_kernel
from pynbodyext.calculate.bins.arrays import BinsArray  # noqa: TC001 - public query annotations
from pynbodyext.calculate.bins.extensions import BinQuery, derived
from pynbodyext.calculate.bins.science import query_factory

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from pynbody.array import SimArray

    from pynbodyext.calculate.bins._particle_inputs import ParticleInputs


_VECTORS = ("angular_momentum", "specific_angular_momentum")


@dataclass(frozen=True)
class SpinQueries:
    """Angular momenta in the current frame. Only angle and retrograde fraction use the reference."""

    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count selected particles contributing to the angular momentum profile in each radial bin.",
            "Count particles in each radial bin, keeping the same membership for all spin components.",
        )
    )
    mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the particle mass used to normalize specific angular momentum in each radial bin.",
            "The denominator of specific angular momentum is Σ m in Msol over the same radial bin.",
        )
    )
    angular_momentum_x: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the x component of total angular momentum in each radial bin in the current frame.",
            "Sum m (r × v)_x in Msol kpc km/s. The sign follows the right-hand rule.",
        )
    )
    angular_momentum_y: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the y component of total angular momentum in each radial bin in the current frame.",
            "Sum m (r × v)_y in Msol kpc km/s. The sign follows the right-hand rule.",
        )
    )
    angular_momentum_z: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the z component of total angular momentum in each radial bin in the current frame.",
            "Sum m (r × v)_z in Msol kpc km/s. The sign follows the right-hand rule.",
        )
    )
    specific_angular_momentum_x: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the x component of specific angular momentum in each radial bin in the current frame.",
            "Compute Σ m (r × v)_x / Σ m in kpc km/s. Zero mass gives NaN.",
        )
    )
    specific_angular_momentum_y: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the y component of specific angular momentum in each radial bin in the current frame.",
            "Compute Σ m (r × v)_y / Σ m in kpc km/s. Zero mass gives NaN.",
        )
    )
    specific_angular_momentum_z: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the z component of specific angular momentum in each radial bin in the current frame.",
            "Compute Σ m (r × v)_z / Σ m in kpc km/s. Zero mass gives NaN.",
        )
    )
    angle_deg: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the angle in degrees between each bin's angular momentum and the reference direction.",
            "Form the angle in degrees between total angular momentum and the reference direction "
            "(default +z). A vanishing total spin has no defined direction.",
        )
    )
    retrograde_fraction: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Measure the mass fraction whose angular momentum projects negatively onto the reference direction.",
            "Divide mass with (r × v)·reference < 0 by the selected bin mass. Perpendicular spins enter "
            "only the denominator.",
        )
    )


_SPIN_COLUMNS = tuple(key for key in SpinQueries.__annotations__ if key not in ("angle_deg", "retrograde_fraction"))


@query_factory
def spin(reference: ArrayLike = _NORTH) -> SpinQueries:
    """Select angular momentum components on r or rxy shells.

    Parameters
    ----------
    reference : array_like, optional
        Nonzero three-vector in the current frame used for angle and retrograde fraction.
        Defaults to +z.

    Returns
    -------
    SpinQueries
        Angular momenta and specific components, count, mass, angle in degrees and retrograde
        mass fraction.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    On centred r or rxy shells in the rest frame, J = sum(m r cross v). Specific angular
    momentum divides J by the shell mass. The angle in degrees compares J with the reference
    direction. Retrograde mass has negative projected angular momentum along that reference.
    Use ``grid.gas[grid.queries.spin().angle_deg]`` for the gas spin angle to +z.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.spin(reference=(0, 0, 1)).angular_momentum_z
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    direction = _reference(reference)
    return SpinQueries(
        **{key: _spin_column(key)() for key in _SPIN_COLUMNS},
        angle_deg=_spin_column("angle_deg")(reference=direction),
        retrograde_fraction=_spin_column("retrograde_fraction")(reference=direction),
    )


def _moments(bins: ParticleInputs, reference: tuple[float, float, float] = _NORTH) -> dict[str, Any]:
    return bins.queries.group(("spin", reference), lambda: _spin.measure(bins.sim, bins, reference))


_SPIN_EXAMPLE = ColumnGroup(
    axis="r",
    factory=spin,
    result=SpinQueries,
    inputs="masses and rest-frame velocities",
    notes="The 3D cross product uses the current origin and velocity frame, including for rxy membership.",
)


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
    @_SPIN_EXAMPLE.document(key)
    @particle_kernel
    def column(bins: ParticleInputs) -> np.ndarray:
        values = _moments(bins)
        vector, _, component = key.rpartition("_")
        if vector in _VECTORS:
            return values[vector][:, "xyz".index(component)]
        return values[key]

    return column


@_SPIN_EXAMPLE.document("angle_deg")
def _spin_angle(columns: Any, *, reference: tuple[float, float, float] = _NORTH) -> SimArray:
    return _from_components(columns, reference)


@_SPIN_EXAMPLE.document("retrograde_fraction")
@particle_kernel
def _retrograde(bins: ParticleInputs, *, reference: tuple[float, float, float] = _NORTH) -> np.ndarray:
    return _moments(bins, reference)["retrograde_fraction"]


@dataclass(frozen=True)
class AbundanceQueries:
    """One chemical budget with optional solar normalization and enrichment channels."""

    count: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Count selected particles in each radial abundance bin.",
            "Count assigned particles before forming a weighted chemical budget.",
        )
    )
    numerator_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the mass of the numerator element in each radial bin.",
            "Sum m X in Msol independently of the weighting field used for N.",
        )
    )
    denominator_mass: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the mass of the denominator element in each radial bin.",
            "Sum m Y in Msol independently of the weighting field used for N.",
        )
    )
    weight: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Sum the particle weights used for the abundance ratio in each radial bin.",
            "Sum the nonnegative weights w in the chosen field's units before weighting either element.",
        )
    )
    number_ratio: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Convert the ratio of weighted element budgets to a number ratio using atomic masses.",
            "Take the ratio of two weighted totals, so particles with Y = 0 can still contribute X.",
        )
    )
    log_abundance: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Report twelve plus the base-ten logarithm of the elemental number ratio.",
            "Output 12 + log10(N) for N > 0, otherwise NaN.",
        )
    )
    relative_abundance: BinQuery[BinsArray] = field(
        metadata=column_metadata(
            "Express the elemental number ratio in dex relative to the supplied solar ratio.",
            "Output log10(N/solar_ratio) in dex with an explicit positive solar number ratio. Nonpositive N gives NaN.",
        )
    )
    source_mass: Mapping[str, BinQuery[BinsArray]] = field(
        metadata=column_metadata(
            "Sum the numerator element mass attributed to one enrichment source in each radial bin.",
            "Sum m X_source in Msol. On every particle the source fractions together must fit within X.",
            selector='source_mass["O_II"]',
        )
    )
    source_fraction: Mapping[str, BinQuery[BinsArray]] = field(
        metadata=column_metadata(
            "Divide one enrichment source's contribution by the total numerator element mass.",
            "Divide Σ m X_source by Σ m X, giving NaN for zero numerator-element mass. The source budget "
            "may be incomplete.",
            selector='source_fraction["O_II"]',
        )
    )


_SOURCES = ("source_mass", "source_fraction")
_CHEM_COLUMNS = tuple(key for key in AbundanceQueries.__annotations__ if key not in _SOURCES)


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


@query_factory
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

    Parameters
    ----------
    numerator : str
        Particle field containing the numerator element mass fraction, e.g. O.
    denominator : str
        Particle field containing the denominator element mass fraction, e.g. H.
    atomic_masses : tuple of float, optional
        Positive atomic masses in numerator and denominator order. Required for nonstandard
        element names.
    solar_ratio : float, optional
        Positive solar number ratio required to compute relative abundance in dex.
    weight_field : str, optional
        Nonnegative weights for the ratio, defaulting to mass.
    source_fields : tuple of str, optional
        Distinct enrichment fields whose mass fractions together fit within the numerator on
        every particle.

    Returns
    -------
    AbundanceQueries
        Element budgets, number and logarithmic ratios and optional source budgets indexed by
        field name.

    See Also
    --------
    Bin1D : Define a bin axis before constructing a query.

    Notes
    -----
    In r or rxy bins, the number ratio is sum(w X)/sum(w Y) times A_Y/A_X for element mass
    fractions X and Y and atomic masses A. Default weights are particle masses. A zero
    denominator gives NaN. Supply a solar number ratio for relative abundance in dex. Use
    ``grid.gas[grid.queries.abundance("O", "H").log_abundance]`` for 12 + log10(O/H). The
    source fractions always use actual element mass.

    Examples
    --------
    Build a deferred field. Call plan(sim) after checking the selection, units and input fields.

    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("r", edges=[0, 1, 2], include_rightmost=False)
    >>> key = grid.queries.abundance("O", "Fe").number_ratio
    >>> plan = grid[key]
    >>> assert grid.queries.describe(key)["available"] and callable(plan)
    """
    params = asdict(_Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields))

    def sources(key: str) -> Mapping[str, BinQuery[BinsArray]]:
        return MappingProxyType({field: _chemical_column(key)(source=field, **params) for field in source_fields})

    return AbundanceQueries(
        **{key: _chemical_column(key)(**params) for key in _CHEM_COLUMNS},
        source_mass=sources("source_mass"),
        source_fraction=sources("source_fraction"),
    )


_CHEM_EXAMPLE = ColumnGroup(
    axis="r",
    factory=abundance,
    arguments='("O", "H", solar_ratio=4.9e-4, source_fields=("O_II",))',
    result=AbundanceQueries,
    sample="sim.gas",
    inputs="gas masses, element mass fractions O and H and oxygen source mass fraction O_II",
    notes="Use element mass fractions X and Y in [0,1]. The number ratio N = (Σ w X / Σ w Y) (A_Y/A_X) "
    "uses atomic masses A and defaults to mass weights w. A zero denominator gives NaN.",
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
    @_CHEM_EXAMPLE.document(key)
    @particle_kernel
    def column(
        bins: ParticleInputs,
        *,
        numerator: str = "",
        denominator: str = "",
        atomic_masses: tuple[float, float] | None = None,
        solar_ratio: float | None = None,
        weight_field: str = "mass",
        source_fields: tuple[str, ...] = (),
        source: str | None = None,
    ) -> ParticleColumn:
        params = _Budget(numerator, denominator, atomic_masses, solar_ratio, weight_field, source_fields)
        if key == "relative_abundance" and solar_ratio is None:
            raise ValueError("Relative abundance requires a solar_ratio.")
        if (key in _SOURCES and source not in source_fields) or (key not in _SOURCES and source is not None):
            raise ValueError("Select an enrichment channel from source_fields for each source column.")
        values = bins.queries.group(("abundance", params), lambda: _abundance.measure(bins.sim, bins, params))
        field = values[key] if source is None else values[key][source]
        return ParticleColumn(field, provenance={"profile_definition": values["profile_definition"]})

    return column


@cache
def register() -> None:
    """Register each scalar component once, keeping element-specific names out of completion."""
    for key in SpinQueries.__annotations__:
        _spin_column(key)
    for key in AbundanceQueries.__annotations__:
        _chemical_column(key)
