"""Bind orbital initial conditions and frequency measurements to upstream calculator results."""

from typing import Any

from pynbodyext.analysis.frequencies import FrequencyMap, frequency_map
from pynbodyext.analysis.orbits import OrbitTrack, integrate_orbit
from pynbodyext.analysis.potential import PotentialModel
from pynbodyext.analysis.potential_quality import replay_quality
from pynbodyext.calculate.nodes.base import CalculatorBase  # noqa: F401 - generated source annotation
from pynbodyext.calculate.nodes.postprocessors import PostprocessorBase
from pynbodyext.calculate.params.fields import Param, record_init_value
from pynbodyext.kernels import _orbits
from pynbodyext.kernels.field_diagnostics import normalize_limits
from pynbodyext.kernels.orbit_units import vectors
from pynbodyext.util.arrays import scalar_in_units

__all__ = ["OrbitIntegration", "OrbitFrequencies", "PotentialQuality", "PotentialTides"]


@PostprocessorBase.dataclass
class OrbitIntegration(PostprocessorBase[OrbitTrack]):
    """Integrate explicit initial conditions in a potential produced by a calculator.

    Parameters
    ----------
    position, velocity : array-like
        Inertial positions and velocities (3,) or (N, 3) in kpc and km/s.
    dt : time
        Signed timestep in Myr.
    steps : int
        Positive integration step count.
    method : {"leapfrog", "yoshida4", "dop853"}, default "leapfrog"
        Fixed second- or fourth-order steps, or adaptive eighth-order integration.
    pattern_speed : frequency, default 0
        Rigid angular velocity about +z in km/s/kpc.
    phase : angle, default 0
        Field orientation at zero time in radians.
    start : time, default 0
        Initial epoch in Myr.
    stride : int, default 1
        Positive divisor of steps between stored samples.
    rtol, atol : float, optional
        Local error tolerances for dop853, default 1e-9 relative and 1e-11
        absolute in kpc and km/s.
    source : calculator
        Produces a PotentialModel in the same centred frame.

    Returns
    -------
    OrbitTrack
        The value of calc.run(sim) contains inertial samples and specific
        conservation diagnostics for each input row.

    See Also
    --------
    PotentialExpansion : Fit the source field.
    integrate_orbit : Integrate directly using a loaded model.

    Notes
    -----
    The initial conditions belong to the recipe. For large ensembles integrate
    the measured field directly to keep the recipe small. The rigid field
    rotates as a whole and does not follow later snapshot evolution.

    Examples
    --------
    Use a centred snapshot named sim with nonzero total mass.

    >>> from pynbodyext.properties import PotentialExpansion, OrbitIntegration
    >>> field = PotentialExpansion(2, nmax=0, lmax=0)
    >>> track = OrbitIntegration([2, 0, 0], [0, 80, 0], dt=1, steps=20, source=field)(sim)
    >>> assert track.time.shape == (21,)
    """

    signature_name = "pynbodyext.properties.OrbitIntegration"
    signature_version = 2

    position: Any
    velocity: Any
    dt: Any = Param.static(kw_only=True)
    steps: int = Param.static(kw_only=True)
    method: str = Param.static(default="leapfrog", kw_only=True)
    pattern_speed: Any = Param.static(default=0.0, kw_only=True)
    phase: Any = Param.static(default=0.0, kw_only=True)
    start: Any = Param.static(default=0.0, kw_only=True)
    stride: int = Param.static(default=1, kw_only=True)
    rtol: float | None = Param.static(default=None, kw_only=True)
    atol: float | None = Param.static(default=None, kw_only=True)

    def __post_init__(self) -> None:
        # Preserve every physical coordinate, even when an array would otherwise
        # exceed the inline signature limit and leave only a digest for replay.
        q, v = _orbits.initial(self.position, self.velocity)
        config = _orbits.settings(
            self.dt, self.steps, self.stride, self.method, self.pattern_speed, self.phase, self.start
        )
        _orbits.tolerances(self.method, self.rtol, self.atol)
        names = ("position", "velocity", "dt", "steps", "stride", "pattern_speed", "phase", "start")
        values = (tuple(map(tuple, q.tolist())), tuple(map(tuple, v.tolist())), *config)
        for name, value in zip(names, values, strict=True):
            setattr(self, name, value)
            record_init_value(self, name, value)

    def process(self, value: PotentialModel) -> OrbitTrack:
        """Integrate all initial conditions together in the resolved field."""
        return integrate_orbit(
            value,
            self.position,
            self.velocity,
            dt=self.dt,
            steps=self.steps,
            method=self.method,
            pattern_speed=self.pattern_speed,
            phase=self.phase,
            start=self.start,
            stride=self.stride,
            rtol=self.rtol,
            atol=self.atol,
        )


@PostprocessorBase.dataclass
class OrbitFrequencies(PostprocessorBase[FrequencyMap]):
    """Measure orbital line frequencies, drift and candidate resonances in a calculator graph.

    Parameters
    ----------
    frame : {"auto", "inertial", "rotating"}, default "auto"
        Analyse field axes automatically, or select a specific frame.
    bar_angle : angle, default 0
        Radians from the fitted x axis to the bar. Align the diagnostic
        axes in the rotating frame without changing the force.
    n_terms : int, default 1
        Lines per axis to seek in each window.
    window_order : int, default 2
        Power of the Hann window.
    min_cycles : float, default 3
        Minimum frequency in bins per window.
    max_order : int, default 6
        Maximum sum of absolute integers in a resonance.
    tolerance : float, default 0.005
        Maximum normalized detuning for candidate relations.
    cylindrical : bool, default False
        Add the radial and signed azimuthal lines. Implied by classify.
    classify : bool, default False
        Add kinematic family candidates. Align the rotating x axis with the bar.
    max_drift : float, default 0.001
        Suppress family labels above this maximum relative invariant error.
    source : calculator
        Produces a uniformly sampled OrbitTrack.

    Returns
    -------
    FrequencyMap
        The value under calc.run(sim).value retains per-orbit angular frequencies
        in km/s/kpc, ratios and fractional changes. Missing peaks are NaN.

    See Also
    --------
    frequency_map : Apply the same analysis to a detached track.
    OrbitIntegration : Integrate an upstream model.

    Notes
    -----
    Resolve the fastest oscillation at the output cadence and the slowest in
    each half. Changes in the strongest line can reflect beating or noise.

    Examples
    --------
    Use a centred snapshot named sim with nonzero total mass.

    >>> from pynbodyext.properties import PotentialExpansion, OrbitIntegration, OrbitFrequencies
    >>> field = PotentialExpansion(2, nmax=0, lmax=0)
    >>> track = OrbitIntegration([2, 0, 0], [0, 80, 0], dt=1, steps=512, source=field)
    >>> assert OrbitFrequencies(source=track)(sim).omega.shape == (1, 3)
    """

    signature_name = "pynbodyext.properties.OrbitFrequencies"

    frame: str = "auto"
    bar_angle: Any = 0.0
    n_terms: int = 1
    window_order: int = 2
    min_cycles: float = 3.0
    max_order: int = 6
    tolerance: float = 0.005
    cylindrical: bool = False
    classify: bool = False
    max_drift: float = 0.001

    def __post_init__(self) -> None:
        self.bar_angle = scalar_in_units(self.bar_angle, "rad", "bar_angle")
        record_init_value(self, "bar_angle", self.bar_angle)

    def process(self, value: OrbitTrack) -> FrequencyMap:
        """Compute a frequency map from the resolved trajectory ensemble."""
        return frequency_map(
            value,
            frame=self.frame,
            bar_angle=self.bar_angle,
            n_terms=self.n_terms,
            window_order=self.window_order,
            min_cycles=self.min_cycles,
            max_order=self.max_order,
            tolerance=self.tolerance,
            cylindrical=self.cylindrical,
            classify=self.classify,
            max_drift=self.max_drift,
        )


@PostprocessorBase.dataclass
class PotentialQuality(PostprocessorBase[dict[str, Any]]):
    """Recheck an adaptive field on its original physical reference sample.

    Parameters
    ----------
    validation : bool, optional
        True requires the held-out positions. False uses the search sample.
        Default to the held-out sample when available.
    limits : mapping, optional
        Replace the stored limits for this replay. Specify positive P95
        limits by metric and optionally by region.
    source : calculator
        An adaptive potential measured in the same axes and physical units.

    Returns
    -------
    dict
        Both calc(sim) and calc.run(sim).value contain regions, thresholds,
        reference status, field identifier and an overall pass flag.

    See Also
    --------
    AdaptiveExpansion : Select a field and record the reference samples.
    replay_quality : Recheck a detached model outside a calculator graph.
    PotentialTides : Compare tidal tensors at two stencil spacings.

    Notes
    -----
    Replay uses the stored acceleration and potential values without accessing
    particles. The overall flag also requires a successful particle reference
    check when available. The default also requires the full original fit
    to have passed. Explicit options screen the requested sample separately.

    Examples
    --------
    For a centred snapshot named sim,

    >>> from pynbodyext.properties import AdaptiveExpansion, PotentialQuality
    >>> fit = AdaptiveExpansion("bar", softening=0.2, candidates="scf")
    >>> check = PotentialQuality(source=fit)(sim)
    >>> assert "bar" in check["regions"]
    """

    signature_name = "pynbodyext.properties.PotentialQuality"

    validation: bool | None = None
    limits: Any = None

    def __post_init__(self) -> None:
        if self.validation is not None and not isinstance(self.validation, bool):
            raise ValueError("validation must be boolean or None.")
        self.limits = normalize_limits(self.limits)
        record_init_value(self, "limits", self.limits)

    def process(self, value: PotentialModel) -> dict[str, Any]:
        """Evaluate the selected budget and keep reference quality distinct."""
        result = replay_quality(value, validation=self.validation, limits=self.limits)
        report = value.quality
        solver_ok = report["reference"]["passed"]
        result.update(
            field_id=report["field_id"],
            goal=report["goal"],
            reference_passed=solver_ok,
            original_passed=report["passed"],
            sample_passed=result["passed"],
        )
        result["passed"] = result["passed"] and solver_ok is not False
        if self.validation is None and self.limits is None:
            result["passed"] = result["passed"] and report["passed"]
        return result


@PostprocessorBase.dataclass
class PotentialTides(PostprocessorBase[dict[str, Any]]):
    """Measure the potential Hessian and signed tidal eigenvalues on a common field.

    Parameters
    ----------
    positions : array-like
        One or more Cartesian positions (..., 3) in physical kpc.
    step : length
        Positive stencil spacing in kpc. Also checked at twice this step.
    source : calculator
        A fixed or adaptive PotentialModel in the same physical chart.

    Returns
    -------
    dict
        Both calc(sim) and calc.run(sim).value include the acceleration Jacobian
        tensor (..., 3, 3), ascending eigenvalues (..., 3) in (km/s)²/kpc²,
        density in Msol/kpc³, relative step change and optional fit quality.
        For adaptive fields, stencil_in_sample_bounds also checks all
        differentiation offsets against the sample envelope.

    See Also
    --------
    PotentialModel : Evaluate the field, its Hessian and signed tidal tensor.
    PotentialQuality : Review the parent field before interpreting derivatives.

    Notes
    -----
    Positive eigenvalues mean stretching. Use the symmetric negative Hessian
    of the conservative field. Stencils must stay in the interpolation domain.
    Small step changes cannot establish that the parent potential is accurate.

    Examples
    --------
    For a centred snapshot named sim,

    >>> from pynbodyext.properties import PotentialExpansion, PotentialTides
    >>> fit = PotentialExpansion(1.0, nmax=0, lmax=0, basis="plummer")
    >>> data = PotentialTides([0.0, 0.0, 0.0], step="1 pc", source=fit)(sim)
    >>> assert data["eigenvalues"].max() < 0
    """

    signature_name = "pynbodyext.properties.PotentialTides"

    positions: Any
    step: Any = Param.static(kw_only=True)

    def __post_init__(self) -> None:
        xyz = vectors(self.positions, "kpc", "positions")
        if not xyz.size:
            raise ValueError("Use nonempty Cartesian positions.")
        self.positions = tuple(xyz.tolist()) if xyz.ndim == 1 else _nested_tuple(xyz.tolist())
        self.step = scalar_in_units(self.step, "kpc", "step")
        if self.step <= 0:
            raise ValueError("Use a positive step.")
        record_init_value(self, "positions", self.positions)
        record_init_value(self, "step", self.step)

    def process(self, value: PotentialModel) -> dict[str, Any]:
        """Compare two stencil spacings on the same physical coordinates."""
        return value.tidal_diagnostics(self.positions, step=self.step)


def _nested_tuple(value: Any) -> Any:
    return tuple(_nested_tuple(v) for v in value) if isinstance(value, list) else value
