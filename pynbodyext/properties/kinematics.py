"""Projected velocity moments in the active frame and their aperture statistics."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from pynbody.snapshot import SimSnap

from pynbodyext.calculate import BinNDResult, CalcRuntime, CalculatorBase, Param, PropertyBase
from pynbodyext.calculate.bins._kinematics import (
    _SPEED,
    _angle as _angle,
    _weights as _weights,
    aperture_radii,
    measure,
    project,
    validate_options,
)
from pynbodyext.calculate.params import RuntimeValueResolver, resolve_value_for

__all__ = ["ProjectedKinematics", "combine_kinematics"]


@PropertyBase.dataclass
class ProjectedKinematics(PropertyBase[dict[str, Any]]):
    """Measure projected velocity maps and cumulative aperture diagnostics.

    Parameters
    ----------
    bins : BinND
        A common Cartesian grid on two axes. Use the remaining axis for
        line-of-sight velocity, positive for recession. Centre the target
        before measurement and apply rotations to the calculator or Pipeline.
    weight_field : str, default "mass"
        Particle masses in Msol or a supplied nonnegative scalar field such
        as band luminosity, retained in its own units.
    band : str, optional
        Select stars and use 10**(-0.4 * magnitude) instead of mass. Reads
        the corresponding Pynbody field (e.g. V_mag). Precompute it to fix
        the stellar population model or supply explicit linear weights.
    systemic_velocity : float or unit-like, default 0
        Velocity subtracted from the line of sight. Numbers use km/s.
    apertures : sequence, optional
        Increasing positive semi-major radii, numbers in kpc. Include
        pixel centres on each boundary. Default to one aperture spanning
        the full grid. Each aperture is centred on the origin.
    axis_ratio, pa_deg : float
        Minor-to-major axis ratio and angle from the first grid axis
        towards the second in degrees. Defaults give circular apertures.

    Returns
    -------
    dict
        Grid geometry and count, weight, velocity, dispersion and v_rms
        maps in (nx, ny) order. Speeds are in km/s. The apertures entry
        contains radius (kpc), covered_area (kpc² of positive weight),
        lambda_r = sum(F R |V|) / sum(F R v_rms) with circular projected
        radius R, and v_over_sigma = sqrt(sum(F V²) / sum(F sigma²)).
        F denotes the pixel weight. The undirected angles photometric_pa_deg
        and kinematic_pa_deg describe the major axis of the projected
        weights and a weighted planar velocity gradient with free intercept.
        misalignment_deg folds their difference into [0, 90]. Undefined
        moments, degenerate axes and ratios with zero denominator are NaN.

    Examples
    --------
    >>> from pynbodyext.calculate import Bin1D
    >>> grid = Bin1D("x", edges=[-2, 0, 2]) @ Bin1D("y", edges=[-2, 0, 2])
    >>> measurement = ProjectedKinematics(grid, apertures=["1 kpc", "2 kpc"])
    >>> measurement(sim.star)["apertures"]["lambda_r"]  # doctest: +SKIP
    """

    signature_name = "pynbodyext.properties.ProjectedKinematics"

    bins: Param[BinNDResult]
    weight_field: str = Param.static(default="mass", kw_only=True)
    band: str | None = Param.static(default=None, kw_only=True)
    systemic_velocity: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    apertures: Param[Any] = Param(default=(), target_units="kpc", kw_only=True)
    axis_ratio: float = Param.static(default=1.0, kw_only=True)
    pa_deg: float = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.bins, CalculatorBase) and self.bins.scope.transforms:
            raise ValueError("Apply transforms to ProjectedKinematics or its Pipeline instead of bins.")
        validate_options(self.weight_field, self.band, self.axis_ratio, self.pa_deg)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        values = super().resolve_params(runtime)
        if isinstance(values["apertures"], (list, tuple)):
            resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "apertures"))
            values["apertures"] = [resolve_value_for(resolver, r, target_units="kpc") for r in values["apertures"]]
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        radii = aperture_radii(params.apertures)
        data = measure(sim, params.bins, params.weight_field, params.band, params.systemic_velocity)
        return project(data, radii, params.axis_ratio, params.pa_deg)


def combine_kinematics(
    result: Mapping[str, Any], *, psf: ArrayLike | None = None, bin_num: ArrayLike | None = None
) -> dict[str, Any]:
    """Mix velocity moments from a live or detached ProjectedKinematics result.

    Both optional inputs use image order (ny, nx). Apply an odd, nonnegative
    PSF kernel to uniform pixels with zero padding, losing flux beyond the
    frame. Then pool moments within each integer group, e.g. AdaptiveMap.bin_num.
    Pixels labelled -1 are excluded. Each retained pixel keeps its local
    weight and receives the group velocity and dispersion. This preserves
    total weight when measuring the recomputed aperture profiles. The count
    map always describes the original particle assignment.
    """
    if psf is None and bin_num is None:
        raise ValueError("Supply a psf or bin_num.")
    radii = np.asarray(result["apertures"]["radius"].in_units("kpc"))
    return project(result, radii, result["axis_ratio"], result["pa_deg"], psf, bin_num)
