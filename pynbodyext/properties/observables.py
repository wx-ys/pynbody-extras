"""Projected signals from the volumes of gas particles in a physical grid."""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalculatorBase, Param, PropertyBase

from ._gas import gas_scalar, gas_volume
from .species import check_gas_input

if TYPE_CHECKING:
    from pynbodyext.plot.image import ImageData

__all__ = ["GasProjection", "gas_projection_image"]

_THOMSON_CM2 = 6.6524587321e-25  # CODATA 2018
_C_CGS = units.c.in_units("cm s^-1")
_Y_PER_K = units.k.in_units("erg K^-1") / (units.m_e.in_units("g") * _C_CGS**2)


def _band_power(sim: SimSnap, params: Any, volume: np.ndarray, em: np.ndarray | None) -> np.ndarray:
    """Particle luminosities in erg/s for the supplied source-frame band."""
    if params.xray_coefficient_field is not None:
        assert em is not None
        return em * gas_scalar(sim, params.xray_coefficient_field, "erg cm^3 s^-1")
    return volume * gas_scalar(sim, params.emissivity_field, "erg s^-1 cm^-3")


def _edges_kpc(sim: SimSnap, bins: BinNDResult, index: int) -> np.ndarray:
    axis = bins.axes[index]
    if not axis.is_continuous:
        raise ValueError("Each projection axis must be continuous.")
    if not np.isfinite(np.asarray(sim[axis.prop])).all():
        raise ValueError(f"Positions along the {axis.prop} axis must be finite.")
    source_units = getattr(axis.mins, "units", None)
    if source_units is None or (axis.units is not None and units.Unit(axis.units) != source_units):
        raise ValueError("Projection axis units must match the position field.")
    # Explicit bounds are assigned in the numeric coordinates of the source field.
    spec = bins.model.calculator.axes_specs[index]
    for name in ("edges", "lows", "highs"):
        bounds = getattr(spec, name)
        if units.has_units(bounds) and bounds.units != source_units:
            raise ValueError(f"Explicit {name} must use the position field's current units ({source_units}).")
    return np.asarray(axis.edges, dtype=float) * source_units.ratio("kpc", **sim.conversion_context())


def _grid(sim: SimSnap, bins: BinNDResult) -> tuple[dict[str, Any], np.ndarray]:
    if not isinstance(bins, BinNDResult) or bins.ndim != 2:
        raise ValueError("bins must define a two-dimensional grid.")
    group = bins.model.particle_bin
    if bins.sim is not sim or group is None:
        raise ValueError("bins must use the same particle view. Filter the measurement or its Pipeline.")
    x, y = (axis.prop for axis in bins.axes)
    axes = ("x", "y", "z")
    if x not in axes or y not in axes or x == y:
        raise ValueError("Projection bins must use two distinct Cartesian axes from x, y and z.")
    x_edges, y_edges = (_edges_kpc(sim, bins, index) for index in (0, 1))
    area = np.outer(np.diff(x_edges), np.diff(y_edges))
    if not np.isfinite(area).all() or np.any(area <= 0):
        raise ValueError("Projection bins must have finite, positive physical areas.")
    return {
        "x_axis": x,
        "y_axis": y,
        "los_axis": next(axis for axis in axes if axis not in (x, y)),
        "x_edges": SimArray(x_edges, "kpc"),
        "y_edges": SimArray(y_edges, "kpc"),
        "pixel_area": SimArray(area, "kpc^2"),
    }, group


@PropertyBase.dataclass
class GasProjection(PropertyBase[dict[str, Any]]):
    """Project optically thin gas onto two physical Cartesian axes.

    Parameters
    ----------
    bins : BinND
        Two continuous axes from x, y and z. The first runs horizontally.
        Supply edges, lows and highs in the position field's current units.
        Unit-bearing vmin and vmax may use any compatible length units.
        Apply gas selection and frame changes to this property or its
        enclosing Pipeline so the grid and velocities share the same frame.
    sz : bool, default True
        Compute Thomson depth, nonrelativistic thermal Compton y and
        kinetic fractional temperature shift. Set False for X-rays only.
    electron_field, temperature_field, hydrogen_field : str
        Electron number density, electron temperature and hydrogen nucleus
        number density. Supply physical fields convertible to cm^-3, K
        and cm^-3, respectively. Number densities can also come from
        GasSpecies.field("ne") and GasSpecies.field("nH").
    xray_coefficient_field, emissivity_field : str, optional
        Request X-rays by supplying one field integrated over the chosen
        source-frame energy band. Give either a coefficient in erg cm^3/s
        multiplied by n_e n_H or volume emissivity in erg/s/cm^3 directly.

    Returns
    -------
    dict
        Maps have shape (nx, ny) in bin order. The result includes count,
        pixel_area in kpc^2, x_edges and y_edges in kpc and the original
        x_axis, y_axis and los_axis coordinate names. SZ maps are
        dimensionless optical_depth, compton_y and ksz_delta_t_over_t.
        X-ray maps are xray_luminosity in erg/s and intrinsic
        xray_surface_brightness in erg/s/cm^2/sr.

    Notes
    -----
    Each particle contributes its full volume V = mass/rho to the pixel
    containing its centre. Empty pixels have zero signal. For pixel area
    A the contribution to optical depth is d_tau = sigma_T n_e V / A.
    Sum d_tau times k_B T/(m_e c^2) for y and times -v_los/c for the
    kinetic signal. Positive velocity along the remaining coordinate is
    receding, independent of the order of the displayed axes.
    Isotropic emission gives L = sum(emissivity V) and brightness L/(4 pi A).
    No absorption, redshift dimming, spectral model or smoothing is applied.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> bins = Bin1D("x", edges=[0, 1, 3]) @ Bin1D("y", edges=[0, 2, 4])
    >>> measure = GasProjection(bins, xray_coefficient_field="band_0p5_2_keV")
    >>> image = gas_projection_image(measure(sim.gas), "compton_y")  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.GasProjection"

    bins: Param[BinNDResult]
    sz: bool = Param.static(default=True, kw_only=True)
    electron_field: Param[str | SimArray] = Param(default="ne", kw_only=True)
    temperature_field: str = Param.static(default="temp", kw_only=True)
    hydrogen_field: Param[str | SimArray] = Param(default="nH", kw_only=True)
    xray_coefficient_field: str | None = Param.static(default=None, kw_only=True)
    emissivity_field: str | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        check_gas_input(self.electron_field, "ne")
        check_gas_input(self.hydrogen_field, "nH")
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to GasProjection or its Pipeline instead of bins.")
        if not isinstance(self.sz, bool):
            raise ValueError("sz must be a boolean.")
        if self.xray_coefficient_field is not None and self.emissivity_field is not None:
            raise ValueError("Specify only one of xray_coefficient_field and emissivity_field.")
        if not self.sz and self.xray_coefficient_field is None and self.emissivity_field is None:
            raise ValueError("Enable SZ or supply an X-ray field.")
        fields = [self.temperature_field]
        fields.extend(f for f in (self.xray_coefficient_field, self.emissivity_field) if f is not None)
        if any(not isinstance(f, str) or not f.strip() for f in fields):
            raise ValueError("Gas field names must be nonempty strings.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        bins = params.bins
        result, group = _grid(sim, bins)
        inside = group >= 0
        pixels = group[inside]
        result["count"] = np.bincount(pixels, minlength=bins.nbins).reshape(bins.shape_bins)
        area = np.asarray(result["pixel_area"].in_units("cm^2"))
        volume = gas_volume(sim)

        def total(values: np.ndarray) -> np.ndarray:
            summed = np.bincount(pixels, weights=values[inside], minlength=bins.nbins)
            if not np.isfinite(summed).all():
                raise ValueError("Projected totals must be finite.")
            return summed.reshape(bins.shape_bins).astype(float, copy=False)

        if params.sz or params.xray_coefficient_field is not None:
            electrons = gas_scalar(sim, params.electron_field, "cm^-3") * volume
        if params.sz:
            temperature = gas_scalar(sim, params.temperature_field, "K")
            velocity = gas_scalar(sim, "v" + result["los_axis"], "cm s^-1", signed=True)
            cross_section = _THOMSON_CM2 * electrons
            result["optical_depth"] = SimArray(total(cross_section) / area, "1")
            result["compton_y"] = SimArray(total(cross_section * temperature) * _Y_PER_K / area, "1")
            result["ksz_delta_t_over_t"] = SimArray(-total(cross_section * velocity) / _C_CGS / area, "1")
        if params.xray_coefficient_field is None and params.emissivity_field is None:
            return result
        em = None
        if params.xray_coefficient_field is not None:
            em = electrons * gas_scalar(sim, params.hydrogen_field, "cm^-3")
        luminosity = total(_band_power(sim, params, volume, em))
        result["xray_luminosity"] = SimArray(luminosity, "erg s^-1")
        result["xray_surface_brightness"] = SimArray(luminosity / (4 * np.pi * area), "erg s^-1 cm^-2 sr^-1")
        return result


def gas_projection_image(result: Mapping[str, Any], field: str) -> "ImageData":
    """Turn a live or stored GasProjection map into a physical image.

    The named field is transposed from bin order to image rows and columns.
    Both axes retain their physical edges in kpc, including nonuniform grids.
    """
    from pynbodyext.plot.image import ImageData

    values = result[field]
    if np.ndim(values) != 2:
        raise ValueError(f"{field!r} is not a projection map.")
    x, y = result["x_edges"], result["y_edges"]
    return ImageData(
        data=np.asarray(values).T,
        x_edges=np.asarray(x),
        y_edges=np.asarray(y),
        x_units=x.units,
        y_units=y.units,
        x_label=result["x_axis"],
        y_label=result["y_axis"],
        label=field,
        units=getattr(values, "units", None),
    )
