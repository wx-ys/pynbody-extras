"""Chemical abundance ratios of selected particles and physical radial gradients."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins.measurements import optional_particle_inputs, owned, stellar
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels import abundance

__all__ = ["AbundanceProfile"]


@PropertyBase.dataclass
class AbundanceProfile(PropertyBase[dict[str, Any]]):
    """Measure mass budgets and an elemental number ratio on the current view.

    Parameters
    ----------
    numerator : str
        Element X mass fraction field.
    denominator : str
        Element Y mass fraction field.
    bins : Bin1D, keyword-only, optional
        Optional spherical or cylindrical radial grid.
    atomic_masses : tuple, keyword-only, optional
        Masses of X and Y in the same atomic units.
    solar_ratio : float, keyword-only, optional
        Solar X/Y number ratio.
    weight_field : str, keyword-only, default mass
        Nonnegative statistical weight.
    source_fields : sequence, keyword-only, default ()
        Distinct source contributions to X per total mass.
    fit_range_kpc : tuple, keyword-only, optional
        Inclusive physical radial fit limits in kpc.

    Returns
    -------
    dict
        ``.run(sim).value`` contains element masses in Msol and dimensionless number
        ratios, integrated or per bin. A profile also gives a log gradient per kpc.

    See Also
    --------
    ChemicalEvolution : Average individual logarithmic abundances by mass.

    Notes
    -----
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

    Examples
    --------
    For gas totalling 6e7 Msol with oxygen and hydrogen mass fractions of 0.01 and 0.7,
    check the oxygen budget.

    >>> from pynbodyext.properties import AbundanceProfile
    >>> import numpy as np
    >>> out = AbundanceProfile("O", "H")(gas)
    >>> assert np.isclose(out["numerator_mass"], 6e5)
    """

    signature_name = "pynbodyext.properties.AbundanceProfile"
    signature_version = 1

    numerator: str
    denominator: str
    bins: Param[BinNDResult | None] = Param(default=None, kw_only=True)
    atomic_masses: tuple[float, float] | None = Param.static(default=None, kw_only=True)
    solar_ratio: float | None = Param.static(default=None, kw_only=True)
    weight_field: str = Param.static(default="mass", kw_only=True)
    source_fields: tuple[str, ...] = Param.static(default=(), kw_only=True)
    fit_range_kpc: tuple[float, float] | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        stellar.validate_abundance(self)
        if self.atomic_masses is not None:
            self.atomic_masses = abundance.atomic_masses(self.numerator, self.denominator, self.atomic_masses)
            record_init_value(self, "atomic_masses", self.atomic_masses)
        abundance.validate_fit_range(self.fit_range_kpc)
        if self.fit_range_kpc is not None and self.bins is None:
            raise ValueError("fit_range_kpc requires bins and increasing nonnegative bounds.")
        _same_frame(self.bins, "AbundanceProfile")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure elemental mass budgets and number ratios and fit a radial gradient when bins are supplied."""
        bins = optional_particle_inputs(params.bins)
        if bins is None:
            return stellar.abundance(sim, None, params)
        settings = stellar.Budget(
            params.numerator,
            params.denominator,
            params.atomic_masses,
            params.solar_ratio,
            params.weight_field,
            params.source_fields,
        )
        result = owned(stellar.budget(sim, bins, settings))
        result.update(
            abundance.gradient(result["r_min"], result["r_max"], result["log_abundance"], params.fit_range_kpc)
        )
        return result
