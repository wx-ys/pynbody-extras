"""Directional radial transport and weighted wind speeds."""

from types import SimpleNamespace
from typing import Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.nodes.sequences import freeze_axis
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import group_totals
from pynbodyext.extensions.properties._flows import _crossings
from pynbodyext.extensions.properties._gas import resolve_shell_params, shell_axis
from pynbodyext.filters.filt import ValueLike
from pynbodyext.kernels.vectors import _unit_vector
from pynbodyext.kernels.weighted_quantiles import weighted_percentiles
from pynbodyext.util.arrays import increasing_edges as _boundaries, required_array

__all__ = ["WindProfile"]


def _speed_cut(params: Any) -> float:
    speed = float(params.vmin)
    if not 0 <= speed < np.inf:
        raise ValueError("vmin must be finite and nonnegative.")
    if params.v200 is None:
        if params.min_v200:
            raise ValueError("A nonzero min_v200 requires v200.")
        return speed
    if not 0 < float(params.v200) < np.inf:
        raise ValueError("v200 must be finite and positive.")
    return max(speed, params.min_v200 * float(params.v200))


def _quantiles(
    values: np.ndarray, weights: np.ndarray, groups: np.ndarray, count: int, percentiles: np.ndarray, method: str
) -> SimArray:
    # Evaluate each cell independently. A large flux in one cell must not
    # affect floating-point resolution in a neighbouring low-flux cell.
    output = np.full((count, len(percentiles)), np.nan)
    order = np.argsort(groups, kind="stable")
    occupied, starts = np.unique(groups[order], return_index=True)
    estimator = "legacy" if method == "interpolated" else method
    for i, group in enumerate(occupied):
        rows = order[starts[i] : starts[i + 1] if i + 1 < starts.size else None]
        support, first, inverse = np.unique(values[rows], return_index=True, return_inverse=True)
        if support.size == rows.size:
            weight = weights[rows[first]]
        else:
            weight = group_totals(inverse, weights[rows], len(support))
        output[group] = [weighted_percentiles(support, weight, p, method=estimator) for p in percentiles]
    return SimArray(output.reshape(-1, 2, len(percentiles)), "km s^-1")


@PropertyBase.dataclass
class WindProfile(PropertyBase[dict[str, Any]]):
    """Split each spherical shell into two polar caps and an equatorial belt.

    Parameters
    ----------
    radial_edges : sequence or calculator
        Increasing nonnegative shell edges in position units or labelled lengths.
    axis : array-like or calculator, keyword-only, default (0.0, 0.0, 1.0)
        Nonzero polar direction.
    polar_angle_deg : float, keyword-only, default 45.0
        Half-angle of each polar cap in degrees.
    vmin : speed or calculator, keyword-only, default 0.0
        Minimum radial speed magnitude in velocity units.
    v200 : speed or calculator, keyword-only, optional
        Halo speed used for the relative threshold.
    min_v200 : float, keyword-only, default 0.0
        Minimum speed in multiples of v200.
    line_of_sight : array-like, keyword-only, optional
        Optional direction for projected speeds.
    hubble_rate : float or quantity, keyword-only, default 0.0
        Expansion rate, Gyr^-1 for bare values.
    percentiles : sequence, keyword-only, default (10.0, 50.0, 90.0)
        Requested percentiles from 0 to 100.
    percentile_method : {"inverted_cdf", "interpolated"}, keyword-only, default "inverted_cdf"
        Select the first speed reaching the requested cumulative weight or
        interpolate on the shifted cumulative weights of distinct speeds.

    Returns
    -------
    dict
        ``.run(sim).value`` contains mass_flux in Msol/yr and momentum rates by shell
        and zone, with a final percentile axis on speed arrays. uncertain_count
        and uncertain_mass (Msol) record directionally unresolved samples per
        shell and zone before the speed cut.

    See Also
    --------
    RadialTransport : Split a flow by temperature rather than angle.

    Notes
    -----
    The second output axis is (polar, equatorial). Polar directions lie
    within polar_angle_deg of either pole of axis. Use bare directions or
    a spin calculator in the same frame. Shells include their lower edge
    and exclude the origin and the upper edge. Apply centering, wrapping,
    family selection and the velocity shift to this calculator or Pipeline.

    Use the larger of vmin and min_v200 times the supplied v200 as an
    inclusive radial speed threshold. Bare speeds use velocity units.
    hubble_rate (default zero, bare values in Gyr^-1) adds H r to the
    velocity vector before measuring. Only use it for peculiar velocities.

    Signed mass_flux is the net of positive outflow_mass_flux and negative
    inflow_mass_flux in Msol/yr. Each term is m v_r / shell width. The two
    momentum fluxes sum m v_r² / width separately, both nonnegative.
    Only strictly outward particles contribute to mass_velocity and
    flux_velocity, radial speed percentiles in km/s weighted by m and
    m v_r. Combine the weights of equal speeds before taking percentiles.
    The default inverse CDF selects a measured speed. The interpolated method
    shifts the cumulative origin to the first distinct speed. A radial component
    within the projection rounding bound contributes zero to the flow.
    Supplying line_of_sight adds signed
    mass_los_velocity and flux_los_velocity projected along that direction
    without changing the selection or weights. Empty rates are zero and
    empty percentiles NaN.

    Examples
    --------
    Use centred gas at 1 kpc flowing outwards in both polar and equatorial directions.

    >>> from pynbodyext.properties import WindProfile
    >>> import numpy as np
    >>> out = WindProfile(["0 kpc", "2 kpc"])(gas)
    >>> assert np.all(out["mass_flux"] > 0)
    """

    signature_name = "pynbodyext.properties.WindProfile"
    signature_version = 3

    radial_edges: Param[Any]
    axis: Param[Any] = Param(default=(0.0, 0.0, 1.0), kw_only=True)
    polar_angle_deg: float = Param.static(default=45.0, kw_only=True)
    vmin: Param[ValueLike] = Param(default=0.0, field_name="vel", kw_only=True)
    v200: Param[ValueLike | None] = Param(default=None, field_name="vel", kw_only=True)
    min_v200: float = Param.static(default=0.0, kw_only=True)
    line_of_sight: Param[Any] = Param(default=None, kw_only=True)
    hubble_rate: Param[ValueLike] = Param(default=0.0, target_units="Gyr^-1", kw_only=True)
    percentiles: tuple[float, ...] = Param.static(default=(10.0, 50.0, 90.0), kw_only=True)
    percentile_method: str = Param.static(default="inverted_cdf", kw_only=True)

    def __post_init__(self) -> None:
        freeze_axis(self, "radial_edges", preserve_unit_dtype=True)
        if not 0 < self.polar_angle_deg < 90 or not 0 <= self.min_v200 < np.inf:
            raise ValueError("Require 0 < polar_angle_deg < 90 and a finite nonnegative min_v200.")
        if self.percentile_method not in ("inverted_cdf", "interpolated"):
            raise ValueError("Choose inverted_cdf or interpolated for percentile_method.")
        p = _boundaries(required_array(self.percentiles, "percentiles"), "percentiles")
        if p.size == 0 or p[0] < 0 or p[-1] > 100:
            raise ValueError("percentiles must be nonempty and lie in [0, 100].")
        for name in ("axis", "line_of_sight"):
            value = getattr(self, name)
            if not isinstance(value, CalculatorBase):
                required_array(value, name)
            elif value.scope.transforms:
                raise ValueError("Apply transforms to WindProfile instead of a direction.")

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve the radial limits of the wind profile's angular zones in snapshot position units."""
        return resolve_shell_params(runtime, super().resolve_params(runtime))

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Measure mass and momentum fluxes and speed percentiles in polar and equatorial zones by shell."""
        shells, edges, _ = shell_axis(params)
        if not np.isfinite(float(params.hubble_rate)):
            raise ValueError("hubble_rate must be finite.")
        context = sim.conversion_context()
        kpc = sim["pos"].units.ratio("kpc", **context)
        kms = sim["vel"].units.ratio("km s^-1", **context)
        msol = sim["mass"].units.ratio("Msol", **context)
        hubble = float(params.hubble_rate) * units.Unit("kpc Gyr^-1").ratio("km s^-1") * kpc / kms
        options = SimpleNamespace(vmin=0.0, mass_field="mass", direction="net")
        flow = _crossings(sim, options, edges[0], edges[-1], hubble=hubble)
        radial = flow.normal_speed
        cut = _speed_cut(params)
        keep = (np.abs(radial) >= cut) & (radial != 0) & (flow.mass > 0)
        velocity = radial[keep] * kms
        shell, _ = shells.assign(flow.coordinates)
        rows = flow.rows[keep]
        mass = flow.mass[keep].astype(float)
        xyz = np.asarray(sim["pos"], float)[flow.rows]
        axis = _unit_vector(required_array(params.axis, "axis"))
        # atan2 includes diagonal particles exactly on a 45-degree cone.
        angles = np.arctan2(np.linalg.norm(np.cross(axis, xyz), axis=1), np.abs(xyz @ axis))
        belt = angles > np.deg2rad(params.polar_angle_deg)
        zones = 2 * shell + belt
        groups = zones[keep]
        count = 2 * shells.nbins
        ambiguous = flow.uncertain & (flow.mass > 0)
        uncertain_mass = group_totals(zones[ambiguous], flow.mass[ambiguous], count)
        # Keep signed native products until reduction. Each group has one width.
        carried = mass * radial[keep]
        factor = flow.rate_units.ratio("Msol yr^-1", **context)

        def mass_rate(index: np.ndarray, products: np.ndarray) -> np.ndarray:
            totals = group_totals(index, products, count)
            return totals.reshape(-1, 2) / shells.widths[:, None] * factor

        pct = np.asarray(params.percentiles, float)
        result: dict[str, Any] = {
            "profile_definition": {
                "polar_angle_deg": params.polar_angle_deg,
                "percentiles": tuple(map(float, pct)),
                "percentile_method": params.percentile_method,
                "vmin_kms": float(params.vmin) * kms,
                "min_v200": params.min_v200,
                "hubble_rate": float(params.hubble_rate),
                "projected": params.line_of_sight is not None,
            },
            "radial_edges": SimArray(edges * kpc, "kpc"),
            "percentiles": pct,
            "axis": axis,
            "polar_angle_deg": params.polar_angle_deg,
            "speed_cut": SimArray(cut * kms, "km s^-1"),
            "uncertain_count": np.bincount(zones[ambiguous], minlength=count).reshape(-1, 2),
            "uncertain_mass": SimArray(uncertain_mass.reshape(-1, 2) * msol, "Msol"),
        }
        outward = velocity > 0
        for name, mask in (("inflow", ~outward), ("outflow", outward)):
            result[f"{name}_mass_flux"] = SimArray(mass_rate(groups[mask], carried[mask]), "Msol yr^-1")
            result[f"{name}_momentum_flux"] = SimArray(
                mass_rate(groups[mask], carried[mask] * velocity[mask]), "Msol km s^-1 yr^-1"
            )
        result["mass_flux"] = SimArray(mass_rate(groups, carried), "Msol yr^-1")
        speeds = {"velocity": velocity[outward]}
        if params.line_of_sight is not None:
            los = _unit_vector(required_array(params.line_of_sight, "line_of_sight"))
            result["line_of_sight"] = los
            speeds["los_velocity"] = (flow.velocity[rows[outward]] + hubble * xyz[keep][outward]) @ los * kms
        for name, value in speeds.items():
            for kind, weights in (("mass", mass), ("flux", carried)):
                result[f"{kind}_{name}"] = _quantiles(
                    value, weights[outward], groups[outward], count, pct, params.percentile_method
                )
        return result
