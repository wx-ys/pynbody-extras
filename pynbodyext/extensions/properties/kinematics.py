"""Projected velocity moments in the active frame and their aperture statistics."""

from typing import Any

from pynbody.snapshot import SimSnap

from pynbodyext.calculate.bins._measurements._kinematics import measure
from pynbodyext.calculate.bins._particle_inputs import particle_inputs
from pynbodyext.calculate.bins.images import ImagePlan, ProjectionImage
from pynbodyext.calculate.bins.result import BinNDResult
from pynbodyext.calculate.nodes._sequences import freeze_axis
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.params.resolution import RuntimeValueResolver, resolve_value_for
from pynbodyext.calculate.runtime.runtime import CalcRuntime
from pynbodyext.extensions.properties._axes import _same_frame
from pynbodyext.kernels.kinematics import _SPEED, aperture_radii, project, validate_options
from pynbodyext.util.arrays import _boundary_values

__all__ = ["ProjectedKinematics"]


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
        .run(sim).value contains the following measurements.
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

    See Also
    --------
    combine_kinematics : Convolve or pool the measured moments.

    Notes
    -----
    For pixel weight F = sum(w), V = sum(w v)/F and sigma² = sum(w (v - V)²)/F.
    The second moment gives v_rms² = V² + sigma². Use a common velocity frame
    across all pixels.

    Examples
    --------
    Use gas at x = 0.5 and 1.5 kpc, y = 0.5 kpc, with opposite z velocities of -10
    and 10 km/s. The xy bin plan sky has edges [0, 1, 2] and [0, 1] kpc.

    >>> import numpy as np
    >>> from pynbodyext.properties import ProjectedKinematics
    >>> data = ProjectedKinematics(sky)(gas)
    >>> np.testing.assert_allclose(data["velocity"][:, 0], [-10, 10])
    """

    signature_name = "pynbodyext.properties.ProjectedKinematics"

    bins: Param[BinNDResult]
    weight_field: str = Param.static(default="mass", kw_only=True)
    band: str | None = Param.static(default=None, kw_only=True)
    systemic_velocity: Param[Any] = Param(default=0.0, target_units=_SPEED, kw_only=True)
    apertures: Param[Any] = Param(default=(), kw_only=True)
    axis_ratio: float = Param.static(default=1.0, kw_only=True)
    pa_deg: float = Param.static(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        _same_frame(self.bins, "ProjectedKinematics")
        validate_options(self.weight_field, self.band, self.axis_ratio, self.pa_deg)
        freeze_axis(self, "apertures", preserve_inline=True, preserve_unit_dtype=True)

    def resolve_params(self, runtime: CalcRuntime) -> dict[str, Any]:
        """Resolve each projected kinematic aperture radius in kpc."""
        values = super().resolve_params(runtime)
        radii = _boundary_values(values["apertures"], "apertures")
        resolver = RuntimeValueResolver(runtime.ctx, runtime.input, ("init", "apertures"))
        if isinstance(radii, (list, tuple)):
            values["apertures"] = [resolve_value_for(resolver, r, target_units="kpc") for r in radii]
        else:
            values["apertures"] = resolve_value_for(resolver, radii, target_units="kpc")
        return values

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Project velocity moments and measure cumulative kinematics in the specified elliptical apertures."""
        radii = aperture_radii(params.apertures)
        data = measure(sim, particle_inputs(params.bins), params.weight_field, params.band, params.systemic_velocity)
        return project(data, radii, params.axis_ratio, params.pa_deg)

    def image(self, field: str = "velocity") -> ImagePlan:
        """Select one projected map for image processing and Kinemetry.

        Parameters
        ----------
        field : str, optional
            Choose velocity (default), dispersion, v_rms, weight, count or pixel_area.

        Returns
        -------
        ImagePlan
            A replayable image with rows along the second bin axis and
            columns along the first, retaining physical pixel edges.

        Examples
        --------
        >>> from pynbodyext.calculate import Bin1D
        >>> from pynbodyext.properties import ProjectedKinematics
        >>> sky = Bin1D("x", -8, 8, 64) @ Bin1D("y", -6, 6, 48)
        >>> rings = ProjectedKinematics(sky).image().kinemetry([2, 4])
        >>> assert rings.operation == "image.kinemetry"
        """
        return ProjectionImage(field)(self)
