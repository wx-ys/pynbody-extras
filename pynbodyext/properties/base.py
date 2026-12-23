"""
Some basic properties that are commonly used as building blocks for more complex properties.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pynbody.array import SimArray

from pynbodyext.calculate import Param, PropertyBase
from pynbodyext.filters.filt import Annulus, BandPass, ValueLike

__all__ = ["PropertyBase", "ParamSum", "ParamContain", "VolumeDensity", "SurfaceDensity", "RadiusAtSurfaceDensity"]


def _normalize_frac(frac: Any) -> tuple[np.ndarray, bool]:
    frac_array = np.asarray([frac] if isinstance(frac, (int, float, np.floating)) else frac, dtype=float)
    if frac_array.ndim != 1:
        raise ValueError("frac must be a scalar or 1D sequence.")
    if not np.all((frac_array > 0) & (frac_array < 1)):
        raise ValueError(f"frac values must be between 0 and 1, got {frac_array}.")
    return frac_array, frac_array.size == 1 and isinstance(frac, (int, float, np.floating))


@PropertyBase.dataclass
class ParamContain(PropertyBase[SimArray]):
    """Interpolate a sorted field at one or more cumulative weight fractions.

    Parameters
    ----------
    cal_key : str, default: "r"
        Field to sort by, commonly radius.
    frac : float or sequence or dynamic value, default: 0.5
        Cumulative fraction or fractions to locate.  Values must be between 0
        and 1.  Calculator-valued fractions are resolved at run time.
    parameter : str, default: "mass"
        Weight field used for the cumulative sum.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns the interpolated key in its original units,
        scalar or in requested fraction order.

    Raises
    ------
    ValueError
        If the total weight is not positive, so there is no fraction to locate.

    See Also
    --------
    ParamSum : Get the total weight in the selected sample.

    Notes
    -----
    Sort by cal_key and form cumulative weights C. Interpolate the key
    against (C - C_first)/(C_last - C_first). This places the innermost
    sample at zero and removes its weight from the normalization. Supply
    nonnegative weights and positive weight beyond that first sample.
    An empty selection triggers a warning followed by IndexError.

    Examples
    --------
    Use four equal-mass stars at 1, 1, 3 and 3 kpc.

    >>> from pynbodyext.properties import ParamContain
    >>> import numpy as np
    >>> radius = ParamContain(0.5)(stars)
    >>> assert np.isclose(radius.in_units("kpc"), 2)
    """

    signature_name = "pynbodyext.properties.ParamContain"

    frac: Param[float] = Param(default=0.5)
    cal_key: str = "r"
    parameter: str = "mass"

    def calculate(self, sim, params=None):
        """Interpolate the sorted key field at the requested normalized cumulative weight fractions."""
        frac = params.frac
        frac_array, frac_is_scalar = _normalize_frac(frac)
        key = sim[params.cal_key]
        weight = sim[params.parameter]
        order = np.argsort(np.asarray(key))
        key_sorted = np.asarray(key)[order]
        weight_sorted = np.asarray(weight)[order]
        cumulative = np.cumsum(weight_sorted)
        denom = float(cumulative[-1] - cumulative[0])
        if denom <= 0.0:
            raise ValueError(f"Non-positive total {params.parameter!r}; cannot compute containment radius.")
        cumulative = (cumulative - cumulative[0]) / denom
        values = np.interp(frac_array, cumulative, key_sorted)
        result: float | np.ndarray = float(values[0]) if frac_is_scalar else values
        contained = SimArray(result)
        if hasattr(key, "units"):
            contained.units = key.units
        if hasattr(sim, "ancestor"):
            contained.sim = sim.ancestor
        return contained


@PropertyBase.dataclass
class ParamSum(PropertyBase[Any]):
    """Sum a field across the current particle selection.

    Parameters
    ----------
    parameter : str
        Field name to sum.

    Returns
    -------
    scalar
        ``.run(sim).value`` returns the scalar total in the input field units.

    See Also
    --------
    ParamContain : Find a cumulative fraction instead.

    Notes
    -----
    Apply the array sum over all axes. A vector field also loses its component
    axis. A sum over an empty selection gives zero after the lifecycle warning.

    Examples
    --------
    Let stars contain four particles of ten million solar masses each.

    >>> from pynbodyext.properties import ParamSum
    >>> mass = ParamSum("mass")(stars)
    >>> assert float(mass.in_units("Msol")) == 4e7
    """

    signature_name = "pynbodyext.properties.ParamSum"

    parameter: str

    def calculate(self, sim: Any, params: Any = None) -> Any:
        """Sum all entries of the requested field over the active particle view."""
        return sim[params.parameter].sum()


@PropertyBase.dataclass
class VolumeDensity(PropertyBase[SimArray]):
    """Average a particle field per unit volume in a spherical shell.

    Parameters
    ----------
    rmax : ValueLike or dynamic value
        Outer radius of the volume.  Calculator-valued radii are resolved at run time
    rmin : ValueLike or dynamic value, default: 0.0
        Inner radius of the volume.  Calculator-valued radii are resolved at run time
    parameter : str
        Field name to use as the weight for the density calculation.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns the field sum per cubic position unit.

    See Also
    --------
    SurfaceDensity : Use projected cylindrical radii.

    Notes
    -----
    Centre the selection before applying Annulus. Divide the shell sum by
    4 pi (rmax³ - rmin³)/3. Use 0 <= rmin < rmax. An additional angular
    cut changes the numerator but leaves this full spherical volume intact.

    Examples
    --------
    Two stars of 1e7 Msol lie within 2 kpc of the origin, and the others lie outside.

    >>> from pynbodyext.properties import VolumeDensity
    >>> import numpy as np
    >>> density = VolumeDensity("2 kpc")(stars)
    >>> assert np.isclose(density.in_units("Msol kpc^-3"), 2e7 / (4 * np.pi * 8 / 3))
    """

    signature_name = "pynbodyext.properties.VolumeDensity"

    rmax: Param[ValueLike] = Param(field_name="pos")
    rmin: Param[ValueLike] = Param(default=0.0, field_name="pos")
    parameter: str = "mass"

    def calculate(self, sim, params=None):
        """Divide the field sum in a spherical shell by its physical volume."""
        selector = Annulus(params.rmin, params.rmax)

        param_sum = sim[selector][params.parameter].sum()
        volume = selector.volume(sim)

        den = param_sum / volume
        if isinstance(volume, float):
            den.units = sim[params.parameter].units / sim["pos"].units ** 3
        den.sim = sim.ancestor
        den.in_units(sim[params.parameter].units / sim["pos"].units ** 3)
        return den


@PropertyBase.dataclass
class SurfaceDensity(PropertyBase[SimArray]):
    """Average a projected field per unit area in a cylindrical annulus.

    Parameters
    ----------
    rmax : ValueLike or dynamic value
        Outer radius of the annulus.  Calculator-valued radii are resolved at run time
    rmin : ValueLike or dynamic value, default: 0.0
        Inner radius of the annulus.  Calculator-valued radii are resolved at run time
    parameter : str
        Field name to use as the weight for the surface density calculation.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns the field sum per squared position unit.

    See Also
    --------
    VolumeDensity : Use a three-dimensional spherical shell.

    Notes
    -----
    Centre the selection and align the disc with xy. BandPass keeps
    rmin < rxy < rmax. Divide the sum by pi (rmax² - rmin²). Use increasing
    nonnegative bounds. Apply any vertical restriction before measurement.

    Examples
    --------
    Two stars of 1e7 Msol fall inside the 2 kpc disc, both away from the axis.

    >>> from pynbodyext.properties import SurfaceDensity
    >>> import numpy as np
    >>> density = SurfaceDensity("2 kpc")(stars)
    >>> assert np.isclose(density.in_units("Msol kpc^-2"), 2e7 / (4 * np.pi))
    """

    signature_name = "pynbodyext.properties.SurfaceDensity"

    rmax: Param[ValueLike] = Param(field_name="pos")
    rmin: Param[ValueLike] = Param(default=0.0, field_name="pos")
    parameter: str = "mass"

    def calculate_with_params(self, sim, params=None):
        """Divide the selected field sum by the area of the specified cylindrical annulus."""
        selector = BandPass("rxy", params["rmin"], params["rmax"])
        param_sum = sim[selector][self.parameter].sum()
        area = np.pi * (params["rmax"] ** 2 - params["rmin"] ** 2)
        den = param_sum / area
        den.units = sim[self.parameter].units / sim["pos"].units ** 2
        den.sim = sim.ancestor
        return den


@PropertyBase.dataclass
class RadiusAtSurfaceDensity(PropertyBase[SimArray]):
    """Find the first sampled crossing of a target projected density.

    Parameters
    ----------
    target : ValueLike or dynamic value
        Target surface density to match.  Calculator-valued targets are resolved at run time.
    mode : str, default: "shell"
        Method to compute the surface density profile.  Options are:
        - "shell": Compute surface density in thin shells (default)
        - "total": Compute surface density using the total mass enclosed within each radius
    parameter : str, default: "mass"
        Field name to use for the surface density calculation.
    r_key : str, default: "rxy"
        Field name to use for the radius in the surface density calculation.
    eps : float, default: 0.01
        Radial width to use for the "shell" mode.  Should be small compared to
        the typical radius of interest.

    Returns
    -------
    SimArray
        ``.run(sim).value`` returns a scalar radius in position units.

    Raises
    ------
    ValueError
        If the radii are all the same, or no shell brackets the target, so there
        is no profile to search.

    See Also
    --------
    SurfaceDensity : Measure a prescribed annulus instead.

    Notes
    -----
    Use physical lengths relative to the current centre. The total mode
    divides enclosed weight by pi r². The shell mode uses the annular
    area for a full width eps in position units. Scan 256 radii then bisect
    the first sign change. A narrow crossing can be missed. Discrete steps
    may bracket a target without attaining exact equality.

    Examples
    --------
    Use four stars of 1e7 Msol in opposite pairs at projected radii 1 and 3 kpc.

    >>> from pynbodyext.properties import RadiusAtSurfaceDensity
    >>> import numpy as np
    >>> radius = RadiusAtSurfaceDensity("2e6 Msol kpc^-2", mode="total")(stars)
    >>> assert np.isclose(radius.in_units("kpc"), np.sqrt(10 / np.pi))
    """

    signature_name = "pynbodyext.properties.RadiusAtSurfaceDensity"

    target: Param[ValueLike]
    parameter: str = "mass"
    mode: str = "shell"
    r_key: str = "rxy"
    eps: float = 0.01

    def __post_init__(self):
        if self.mode not in ("shell", "total"):
            raise ValueError(f"Invalid mode: {self.mode}. Expected 'shell' or 'total'.")

    def _target_value(self, sim, params=None):
        surf_units = sim[params.parameter].units / sim["pos"].units ** 2
        raw_target = params["target"]
        return self._in_sim_units(raw_target, params.parameter, sim, target_units=surf_units)

    @staticmethod
    def _sigma_at_radius(r_val: float, r_sorted: np.ndarray, m_cum: np.ndarray, eps: float, mode: str) -> float:
        if r_val <= 0:
            return 0.0

        if mode == "total":
            hi = np.searchsorted(r_sorted, r_val, side="right")
            if hi <= 0:
                return 0.0
            m_inside = m_cum[hi - 1]
            area = np.pi * (r_val**2)
            return 0.0 if area <= 0 else float(m_inside / area)

        rin = max(r_val - 0.5 * eps, 0.0)
        rout = r_val + 0.5 * eps
        if rout <= 0:
            return 0.0

        lo = np.searchsorted(r_sorted, rin, side="left")
        hi = np.searchsorted(r_sorted, rout, side="right")

        if hi <= 0 or hi <= lo:
            return 0.0

        m_shell = m_cum[hi - 1] - (m_cum[lo - 1] if lo > 0 else 0.0)
        area_shell = np.pi * (rout**2 - rin**2)
        return 0.0 if area_shell <= 0 else float(m_shell / area_shell)

    def calculate(self, sim, params=None):
        """Bisect the first sampled radial interval that brackets the target surface density."""
        r_arr = sim[params.r_key]
        m_arr = sim[params.parameter]

        pos_units = sim["pos"].units
        mass_units = sim[params.parameter].units

        r_vals = np.asarray(r_arr.in_units(pos_units))
        m_vals = np.asarray(m_arr.in_units(mass_units))

        idx = np.argsort(r_vals)
        r_sorted = r_vals[idx]
        m_sorted = m_vals[idx]
        m_cum = np.cumsum(m_sorted)

        r_min = float(r_sorted[0])
        r_max = float(r_sorted[-1])
        if r_max <= r_min:
            raise ValueError("Degenerate radius distribution")

        target = self._target_value(sim, params)

        sample_grid = np.linspace(max(r_min, params.eps), r_max, 256)
        sigma_grid = np.array(
            [self._sigma_at_radius(r, r_sorted, m_cum, params.eps, params.mode) for r in sample_grid], dtype=float
        )

        diff = sigma_grid - target
        sign_changes = np.where(np.signbit(diff[:-1]) != np.signbit(diff[1:]))[0]
        if len(sign_changes) == 0:
            raise ValueError("Could not bracket target surface density")

        left = float(sample_grid[sign_changes[0]])
        right = float(sample_grid[sign_changes[0] + 1])

        for _ in range(80):
            mid = 0.5 * (left + right)
            sigma_mid = self._sigma_at_radius(mid, r_sorted, m_cum, params.eps, params.mode)
            if abs(sigma_mid - target) < 1e-10:
                left = right = mid
                break
            sigma_left = self._sigma_at_radius(left, r_sorted, m_cum, params.eps, params.mode)
            if (sigma_left - target) * (sigma_mid - target) <= 0:
                right = mid
            else:
                left = mid

        radius = SimArray(0.5 * (left + right))
        radius.units = pos_units
        radius.sim = sim.ancestor
        return radius
