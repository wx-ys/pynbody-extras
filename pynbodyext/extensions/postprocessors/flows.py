"""Instantaneous flow measurements in the current particle frame."""

from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray

from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - inherited source annotation
from pynbodyext.calculate.nodes.pipeline import Pipeline
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param  # noqa: F401 - inherited source annotation
from pynbodyext.extensions._shared.contracts import is_measurement
from pynbodyext.util.arrays import quantity_values, required_array

__all__ = ["MassLoading"]


def _mass_rate(value: Any, name: str, shape: tuple[int, ...] | None = None) -> SimArray:
    """Detach a real, nonnegative mass rate and use common units for ratios."""
    column = required_array(value, name)
    if not units.has_unit(column) or np.asarray(column).dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real mass rate with units.")
    if shape is not None and np.shape(column) != shape:
        raise ValueError(f"{name} must have shape {shape}.")
    try:
        values = quantity_values(column, "Msol yr^-1")
    except units.UnitsException as exc:
        raise ValueError(f"{name} must have units of mass per time.") from exc
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must be finite and nonnegative.")
    return SimArray(np.array(values, dtype=float, copy=True), "Msol yr^-1")


@PostprocessorBase.dataclass
class MassLoading(PostprocessorBase[dict[str, SimArray]]):
    """Normalize wind rates by a separately measured star formation rate.

    Parameters
    ----------
    source : Pipeline, keyword-only
        Named outflow and sfr calculator outputs as described below.

    Returns
    -------
    dict
        ``.run(sim).value`` copies wind arrays, converts each mass rate and sfr to Msol/yr and adds
        dimensionless mass_loading by shell or slab and phase.

    See Also
    --------
    StarFormationRate : Provide a recent stellar formation rate.

    Notes
    -----
    Use source=Pipeline({"outflow": wind, "sfr": rate}) with a
    RadialTransport or PlanarTransport set to direction="outflow".
    Supply a finite nonnegative scalar SFR in mass per time. Select gas
    on the wind branch when the rate uses stars. Divide each mass flux
    by the SFR, with no delay. Optional metal flux gives metal_loading
    and outflow_metallicity (metal flux divided by mass flux). Undefined
    ratios are NaN.

    Examples
    --------
    Use outward gas within 2 kpc and stars with massform, tform and a nonzero 100 Myr
    rate.

    >>> from pynbodyext.properties import MassLoading
    >>> from pynbodyext.calculate import Pipeline
    >>> from pynbodyext.filters import FamilyFilter
    >>> from pynbodyext.properties import RadialTransport, StarFormationRate
    >>> wind = RadialTransport([0, 2], direction="outflow").filter(FamilyFilter("gas"))
    >>> source = Pipeline({"outflow": wind, "sfr": StarFormationRate()})
    >>> out = MassLoading(source=source)(sim)
    >>> assert out["mass_loading"][0, 0] > 0
    """

    signature_name = "pynbodyext.properties.MassLoading"
    signature_version = 1

    def __post_init__(self) -> None:
        if not isinstance(self.source, Pipeline) or "sfr" not in self.source.outputs:
            raise ValueError("Use a Pipeline with outflow and sfr outputs.")
        wind = self.source.outputs.get("outflow")
        if (
            not (is_measurement(wind, "RadialTransport") or is_measurement(wind, "PlanarTransport"))
            or wind.direction != "outflow"
        ):
            raise ValueError("outflow must use a transport measurement with direction='outflow'.")

    def process(self, value: Any) -> dict[str, SimArray]:
        """Normalize mass flux and any metal flux by the supplied scalar star formation rate."""
        sfr = _mass_rate(value["sfr"], "sfr", ())

        def ratio(numerator: SimArray, denominator: SimArray) -> SimArray:
            den = np.asarray(denominator)
            result = np.full(numerator.shape, np.nan)
            np.divide(np.asarray(numerator), den, out=result, where=den > 0)
            return SimArray(result, "1")

        outflow = value["outflow"]
        mass = _mass_rate(outflow["mass_flux"], "mass_flux")
        data = {"mass_flux": mass}
        for key, column in outflow.items():
            if key == "mass_flux":
                continue
            if key == "metal_mass_flux":
                data[key] = _mass_rate(column, key, mass.shape)
            elif key in ("mass_flux_by_side", "metal_mass_flux_by_side"):
                data[key] = _mass_rate(column, key, (*mass.shape, 2))
            else:
                data[key] = column.copy()
        data["sfr"] = sfr
        data["mass_loading"] = ratio(mass, sfr)
        if "metal_mass_flux" in data:
            metal = data["metal_mass_flux"]
            data["metal_loading"] = ratio(metal, sfr)
            data["outflow_metallicity"] = ratio(metal, mass)
        return data
