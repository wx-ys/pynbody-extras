"""Bind one stored potential, stellar measurement or trajectory to orbital diagnostics."""

from copy import deepcopy
from typing import Any

from pynbodyext.analysis.action_fit import OrbitActionFit, fit_options, fit_orbit_actions
from pynbodyext.analysis.actions import ActionAngles, action_options, orbital_actions, validate_toy
from pynbodyext.analysis.guiding import GuidingOrbits, guiding_centre
from pynbodyext.analysis.orbital_frame import basis
from pynbodyext.analysis.orbits import OrbitTrack, phase_points
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.kernels.orbit_units import MOMENTUM, physical
from pynbodyext.util._integers import as_integer
from pynbodyext.util.arrays import increasing_edges, scalar_in_units

__all__ = ["OrbitalActions", "GuidingCentre", "FitOrbitActions"]


def _freeze_points(plan: Any) -> None:
    """Normalize chart and tracer coordinates once for replay in physical units."""
    if (plan.position is None) != (plan.velocity is None):
        raise ValueError("Supply both position and velocity or neither.")
    if plan.position is not None:
        p, v = phase_points(plan.position, plan.velocity, allow_empty=False)
        plan.position, plan.velocity = tuple(map(tuple, p.tolist())), tuple(map(tuple, v.tolist()))
        record_init_value(plan, "position", plan.position)
        record_init_value(plan, "velocity", plan.velocity)
    if plan.axis is not None:
        basis(plan.axis)
        plan.axis = tuple(map(float, plan.axis))
        record_init_value(plan, "axis", plan.axis)


@PostprocessorBase.dataclass
class OrbitalActions(PostprocessorBase[ActionAngles]):
    """Measure instantaneous actions, angles and frequencies of identified or explicit tracers.

    Parameters
    ----------
    position, velocity : array-like, optional
        Inertial (3,) or (N, 3) kpc and km/s vectors for a field source.
        Omit both for measured stars.
    method : str, default "auto"
        Choose isochrone, spherical, cylindrical, staeckel or adiabatic,
        or use automatic selection based on the reference field.
    axis : array-like, optional
        Directed pole, by default the measured pole or positive z.
    symmetrize : bool, default False
        Use the even azimuthal average of the centred model.
    focal_length : length, optional
        Positive fixed prolate focal length in kpc instead of local estimation.
    order : int, default 64
        Even quadrature order in [8, 512].
    rtol : float, default 1e-6
        Relative action convergence tolerance.
    gamma : float, default 0
        Adiabatic radial correction in units of the vertical action.
    max_defect : float, default 0.1
        Upper bound on the normalized potential cross difference.
    source : calculator
        Produces StellarFeatures or a PotentialModel.

    Returns
    -------
    ActionAngles
        The value of calc.run(sim) has separate masks for actions, frequencies
        and phases, in radial, signed azimuthal and vertical order.

    See Also
    --------
    orbital_actions : Direct estimator and assumptions.
    FitOrbitActions : Use a time series to test the local approximation.

    Notes
    -----
    Estimates refer to a stationary field with symmetry about the selected
    pole. Reject missing roots and systematic separation failures separately.

    Examples
    --------
    Given a centred mixed-family snapshot sim,

    >>> from pynbodyext.properties import OrbitalActions, StellarKinematics
    >>> plan = OrbitalActions(source=StellarKinematics(), symmetrize=True)
    >>> assert plan(sim).actions.shape[1] == 3
    """

    signature_name = "pynbodyext.properties.OrbitalActions"

    position: Any = None
    velocity: Any = None
    method: str = Param.static(default="auto", kw_only=True)
    axis: Any = Param.static(default=None, kw_only=True)
    symmetrize: bool = Param.static(default=False, kw_only=True)
    focal_length: Any = Param.static(default=None, kw_only=True)
    order: int = Param.static(default=64, kw_only=True)
    rtol: float = Param.static(default=1e-6, kw_only=True)
    gamma: float = Param.static(default=0.0, kw_only=True)
    max_defect: float = Param.static(default=0.1, kw_only=True)

    def __post_init__(self) -> None:
        _freeze_points(self)
        self.focal_length, self.order, self.rtol, self.gamma, self.max_defect = action_options(
            self.method, self.focal_length, self.order, self.rtol, self.gamma, self.max_defect, self.symmetrize
        )
        for name in ("focal_length", "order", "rtol", "gamma", "max_defect"):
            record_init_value(self, name, getattr(self, name))

    def process(self, value: Any) -> ActionAngles:
        """Use the stored field and the exact target order in the source."""
        return orbital_actions(
            value,
            self.position,
            self.velocity,
            method=self.method,
            axis=self.axis,
            symmetrize=self.symmetrize,
            focal_length=self.focal_length,
            order=self.order,
            rtol=self.rtol,
            gamma=self.gamma,
            max_defect=self.max_defect,
        )


@PostprocessorBase.dataclass
class GuidingCentre(PostprocessorBase[GuidingOrbits]):
    """Solve for guiding circles of stars or explicit phase points in a measured field.

    Parameters
    ----------
    position, velocity : array-like, optional
        Inertial (3,) or (N, 3) positions and velocities in kpc and km/s.
        Omit both for measured stars.
    axis : array-like, optional
        Directed pole, by default the measured pole or positive z.
    radii : array-like, optional
        Increasing positive model sampling radii in kpc.
    nphi : int, default 64
        Azimuth samples per ring. Exactly aligned symmetric fields need only one sample.
    min_lz : angular momentum, default 0
        Exclude |Lz| at or below this value in kpc km/s.
    allow_average : bool, default False
        Accept reference circles from an azimuthal average in an asymmetric field.
    source : calculator
        Produces StellarFeatures, a PotentialModel or a RotationCurve result.

    Returns
    -------
    GuidingOrbits
        The value of calc.run(sim) retains guiding radii in kpc, both
        circularity definitions and individual failure codes.

    See Also
    --------
    guiding_centre : Interpret energy support, local amplitude and root tests.

    Notes
    -----
    A speed curve provides no escape test. Stable retrograde circles keep
    negative angular momentum and a positive guiding radius.

    Examples
    --------
    Given a centred mixed-family snapshot sim,

    >>> from pynbodyext.properties import GuidingCentre, StellarKinematics
    >>> plan = GuidingCentre(source=StellarKinematics(), allow_average=True)
    >>> assert len(plan(sim).guiding_radius) <= len(sim.star)
    """

    signature_name = "pynbodyext.properties.GuidingCentre"

    position: Any = None
    velocity: Any = None
    axis: Any = Param.static(default=None, kw_only=True)
    radii: Any = Param.static(default=None, kw_only=True)
    nphi: int = Param.static(default=64, kw_only=True)
    min_lz: Any = Param.static(default=0.0, kw_only=True)
    allow_average: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        _freeze_points(self)
        self.min_lz = scalar_in_units(self.min_lz, MOMENTUM, "min_lz")
        self.nphi = as_integer(self.nphi, "nphi", 4)
        if self.min_lz < 0 or not isinstance(self.allow_average, bool):
            raise ValueError("Use nonnegative min_lz and Boolean allow_average.")
        if self.radii is not None:
            r = increasing_edges(physical(self.radii, "kpc", "radii"), "radii")
            if len(r) < 2 or r[0] <= 0:
                raise ValueError("Use at least two positive radii.")
            self.radii = tuple(r.tolist())
        for name in ("radii", "min_lz", "nphi"):
            record_init_value(self, name, getattr(self, name))

    def process(self, value: Any) -> GuidingOrbits:
        """Evaluate the unique stable branch on the measured support."""
        return guiding_centre(
            value,
            self.position,
            self.velocity,
            axis=self.axis,
            radii=self.radii,
            nphi=self.nphi,
            min_lz=self.min_lz,
            allow_average=self.allow_average,
        )


@PostprocessorBase.dataclass
class FitOrbitActions(PostprocessorBase[OrbitActionFit]):
    """Fit a generating function to a measured ensemble of stationary orbits.

    Parameters
    ----------
    toy : PotentialModel, optional
        Spherical or exactly separable oblate model. Default uses a fitted oscillator.
    max_order : int, default 4
        Maximum meridional harmonic order from 2 to 16.
    min_cycles : float, default 1
        Required span in turns for every retained phase combination.
    max_drift : float, default 1e-4
        Maximum normalized energy and angular momentum spans.
    max_residual : float, default 0.05
        Maximum RMS angle error in radians and relative action residual.
    spectrum : bool, default False
        Also compute the independent finite-window frequency map.
    source : calculator
        Typically OrbitIntegration producing a static orbit track.

    Returns
    -------
    OrbitActionFit
        The value of calc.run(sim) contains fitted constants, support,
        design conditioning and residuals per orbit.

    See Also
    --------
    fit_orbit_actions : Fit an already measured trajectory.

    Notes
    -----
    Intended for regular circulating trajectories with resolved radial
    and vertical phases. Fitted constants are withheld for failed rows.
    For a measured toy with large arrays, use to_signature with sufficient
    inline_array_bytes to embed those arrays for reconstruction.

    Examples
    --------
    Given the calculator integration and its source snapshot sim,

    >>> from pynbodyext.properties import FitOrbitActions
    >>> assert FitOrbitActions(source=integration)(sim).actions.shape[1] == 3
    """

    signature_name = "pynbodyext.properties.FitOrbitActions"
    toy: Any = Param.static(default=None, kw_only=True)
    max_order: int = Param.static(default=4, kw_only=True)
    min_cycles: float = Param.static(default=1.0, kw_only=True)
    max_drift: float = Param.static(default=1e-4, kw_only=True)
    max_residual: float = Param.static(default=0.05, kw_only=True)
    spectrum: bool = Param.static(default=False, kw_only=True)

    def __post_init__(self) -> None:
        fit_options(self.max_order, self.min_cycles, self.max_drift, self.max_residual, self.spectrum)
        if self.toy is not None:
            if not isinstance(self.toy, dict) or set(self.toy) not in (
                {"components", "gravity"},
                {"components", "gravity", "quality"},
            ):
                raise ValueError("Supply an integrable potential as toy.")
            validate_toy(PotentialModel(self.toy))
            self.toy = deepcopy(dict(self.toy))
            record_init_value(self, "toy", self.toy)

    def process(self, value: OrbitTrack) -> OrbitActionFit:
        """Recover an independent fit with fixed harmonic and acceptance settings."""
        return fit_orbit_actions(
            value,
            toy=None if self.toy is None else PotentialModel(self.toy),
            max_order=self.max_order,
            min_cycles=self.min_cycles,
            max_drift=self.max_drift,
            max_residual=self.max_residual,
            spectrum=self.spectrum,
        )
