"""Spherical dynamical times and gas cooling on particles or shells."""

from typing import Any, Literal

from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._freefall import evaluate, validate
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.extensions.properties._cgm import _check_cooling_inputs, resolve_cooling_params
from pynbodyext.util._particle_fields import check_field_names as _check_names

__all__ = ["FreeFallProfile"]


@PropertyBase.dataclass
class FreeFallProfile(PropertyBase[dict[str, Any]]):
    """Measure free-fall times using all selected gravitating families.

    Parameters
    ----------
    radial_edges : sequence or calculator, optional
        Increasing nonnegative shell edges in position units or labelled lengths.
    boundary : {"strict", "inclusive"}, keyword-only, default strict
        Exclude or include matter at the evaluation radius.
    definition : {"mean_density", "local"}, keyword-only, default mean_density
        Time convention given below.
    cooling_time_field : str or GasSpeciesField, keyword-only, optional
        Cooling times, exclusive with a loss rate.
    cooling_rate_field : str or GasSpeciesField, keyword-only, optional
        Specific energy loss rate, positive for cooling.
        Cooling times exclude replaced EOS rows and masked table values.
    thermal_field : str, keyword-only, default u
        Stored gas specific internal energy field.

    Returns
    -------
    dict
        ``.run(sim).value`` contains enclosed_mass in Msol and free_fall_time in Gyr
        per particle or per shell midpoint.

    See Also
    --------
    HaloEquilibrium : Compare pressure support with the same enclosed gravity.

    Notes
    -----
    Center and unwrap the halo first. The default mean_density convention
    uses sqrt(3 pi / (32 G rho_bar)) for the mean enclosed density. local
    uses sqrt(2 r³ / (G M)) as in HaloEquilibrium. strict counts M(<r),
    inclusive counts M(<=r), treating every particle at the same radius
    alike. Zero radius or zero enclosed mass gives NaN.

    Without radial_edges, radius, enclosed_mass and free_fall_time follow
    the input order. Optional cooling_time and cooling_to_free_fall are
    NaN outside gas and for nonpositive losses. Supply a cooling time or
    a specific loss rate and stored specific internal energy. Both
    cooling inputs accept a field name or a matching GasSpecies.field.

    With radial_edges, evaluate gravity at arithmetic shell midpoints.
    Shells are half open and bare edges use position units. cooling_time
    averages cooling gas by mass and cooling_to_free_fall divides it by
    the midpoint free-fall time. On particles with both times defined,
    mean_cooling_to_free_fall averages individual ratios by mass, whereas
    ratio_of_means divides the mass-weighted means. paired_mass records
    that common sample. Undefined averages are NaN. Outputs use physical
    kpc, Msol and Gyr.

    Examples
    --------
    Use four stars of 1e7 Msol, two at 1 kpc and two at 3 kpc. Include tied radii.

    >>> from pynbodyext.properties import FreeFallProfile
    >>> import numpy as np
    >>> out = FreeFallProfile(boundary="inclusive")(stars)
    >>> assert np.allclose(out["enclosed_mass"], [2e7, 2e7, 4e7, 4e7])
    """

    signature_name = "pynbodyext.properties.FreeFallProfile"
    signature_version = 1

    radial_edges: Param[Any] = Param(default=None)
    boundary: Literal["strict", "inclusive"] = Param.static(default="strict", kw_only=True)
    definition: Literal["mean_density", "local"] = Param.static(default="mean_density", kw_only=True)
    cooling_time_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    cooling_rate_field: Param[str | SimArray] | None = Param(default=None, kw_only=True)
    thermal_field: str = Param.static(default="u", kw_only=True)

    def __post_init__(self) -> None:
        _check_cooling_inputs(self.cooling_time_field, self.cooling_rate_field)
        freeze_axis(self, "radial_edges", preserve_unit_dtype=True)
        validate(self.boundary, self.definition)
        _check_names(self.thermal_field)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve optional shell boundaries for the free-fall profile in the active position units."""
        return resolve_cooling_params(runtime, super().resolve_params(runtime), self.cooling_rate_field)

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Evaluate enclosed mass and free-fall time at particle radii or shell midpoints."""
        result = evaluate(sim, params, params.radial_edges)
        if params.radial_edges is not None:
            result["profile_definition"] = {
                "free_fall": params.definition,
                "boundary": params.boundary,
                "cooling_time": self.cooling_time_field.signature_key
                if is_measurement(self.cooling_time_field, "GasSpeciesField")
                else self.cooling_time_field,
                "cooling_rate": self.cooling_rate_field.signature_key
                if is_measurement(self.cooling_rate_field, "GasSpeciesField")
                else self.cooling_rate_field,
                "thermal_field": params.thermal_field,
            }
        return result
