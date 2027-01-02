"""Test-particle orbits and diagnostics in a static or rigidly rotating potential."""

from typing import TYPE_CHECKING, Any

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.frequencies import FrequencyMap, frequency_map
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.kernels import _orbits
from pynbodyext.kernels._orbit_units import ResolvedField
from pynbodyext.kernels.orbit_units import ENERGY, FREQUENCY, KPC_PER_MYR, MOMENTUM, SPEED, TIME, physical, vectors
from pynbodyext.util.arrays import scalar_in_units

if TYPE_CHECKING:
    from pynbodyext.kernels.orbit_units import Field

__all__ = ["OrbitTrack", "integrate_orbit"]


class PreparedOrbitField:
    """Share one checked numerical field across many independent integration batches."""

    def __init__(self, potential: Any, *, backend: str = "auto") -> None:
        if not isinstance(backend, str) or backend not in ("auto", "native", "numpy"):
            raise ValueError("backend must be auto, native or numpy.")
        self._resolved: ResolvedField
        self.potential_quality: dict[str, Any] | None = None
        if isinstance(potential, PreparedOrbitField):
            self._resolved = potential._resolved
            self.potential_quality = potential.potential_quality
        elif callable(potential):
            self._resolved = ResolvedField(_orbits.external_field(potential), ())
        elif callable(getattr(potential, "_field", None)):
            if hasattr(potential, "quality_summary"):
                self.potential_quality = potential.quality_summary().get("potential_quality")
            resolved = potential._field() if backend == "auto" else potential._field(backend)
            self._resolved = resolved if isinstance(resolved, ResolvedField) else ResolvedField(resolved, ())
        else:
            raise TypeError("Supply a PotentialModel or a callable returning potential and acceleration.")
        if backend not in ("auto", self.backend):
            raise ValueError(f"Requested backend {backend!r} conflicts with the prepared {self.backend!r} field.")

    @property
    def evaluate(self) -> "Field":
        """Return the already selected numerical function."""
        return self._resolved.evaluate

    @property
    def component_backends(self) -> tuple[str, ...]:
        """Return the implementations in component order, or an empty tuple for an external callback."""
        return self._resolved.component_backends

    @property
    def backend(self) -> str:
        """Report an actual common implementation, a mixed model or an external field."""
        names = self.component_backends
        if not names:
            return "external"
        return names[0] if len(set(names)) == 1 else "mixed"


def figure_vectors(
    x: np.ndarray, time: np.ndarray, omega: float, phase: float | np.ndarray, *, inverse: bool = False
) -> np.ndarray:
    """Resolve inertial vectors on the figure axes without changing the velocity zero."""
    if not omega and not np.any(phase):
        return x
    theta = phase + omega * KPC_PER_MYR * time
    return _orbits.rotate(x, theta if inverse else -theta)


def orbit_settings(
    *,
    dt: Any,
    steps: int,
    stride: int = 1,
    method: str = "leapfrog",
    pattern_speed: Any = 0.0,
    phase: Any = 0.0,
    start: Any = 0.0,
    rtol: float | None = None,
    atol: float | None = None,
) -> dict[str, Any]:
    """Resolve a complete integration recipe before dispatch to independent batches."""
    clock = _orbits.settings(dt, steps, stride, method, pattern_speed, phase, start)
    accuracy = _orbits.tolerances(method, rtol, atol)
    fields = ("dt", "steps", "stride", "pattern_speed", "phase", "start")
    result: dict[str, Any] = dict(zip(fields, clock, strict=True), method=method)
    if accuracy is not None:
        result.update(rtol=accuracy[0], atol=accuracy[1])
    return result


class OrbitTrack(Measurement):
    """Uniformly sampled inertial trajectories and specific conservation diagnostics.

    Attributes
    ----------
    backend, component_backends : str and tuple
        Actual potential evaluator and ordered component implementations.
    time, dt : SimArray
        Output epochs (T,) and signed integration step, in Myr.
    position, velocity : SimArray
        Inertial arrays (T, N, 3) in kpc and km/s, including both endpoints.
    energy, jacobi : SimArray
        Specific energy and E - pattern_speed * Lz in (km/s)², shape (T, N).
    angular_momentum : SimArray
        Specific inertial angular momentum (T, N, 3) in kpc km/s.
    invariant : str
        "energy" for static fields or "jacobi" for rigid rotation.
    invariant_error, relative_error : array
        Signed invariant change in (km/s)² and absolute change divided by the
        initial magnitude, shape (T, N). Zero denominators yield NaN.
    max_absolute_error, max_relative_error : array
        Worst absolute and relative errors over all completed outer steps per orbit.
    method, steps, stride, force_evaluations : str or int
        Integrator, number of steps, output stride and total calls to the field.
    pattern_speed, phase : SimArray
        Rigid speed in km/s/kpc and angle in radians at time zero.
    accepted_dt, rtol, atol : SimArray and floats, optional
        Signed internal steps in Myr and local error tolerances for dop853.

    See Also
    --------
    integrate_orbit : Produce these trajectories from initial phase-space vectors.
    frequency_map : Measure orbital lines with the desired frame and window.

    Notes
    -----
    All energies are per unit mass. A small invariant drift checks numerical
    integration in the assumed potential. A trajectory can still accumulate phase
    error or respond to inaccuracies of the field.

    For an adaptive field, potential_quality preserves the fit decision.
    The optional in_sample_bounds flag checks the initial point, completed
    steps and saved samples against the tested radial and height envelope.
    Excursions between those points can still go undetected.

    Examples
    --------
    >>> from pynbodyext.properties import fit_potential
    >>> model = fit_potential([[2, 0, 0]], [1e9], nmax=0, lmax=0)
    >>> orbit = model.integrate([1, 0, 0], [0, 40, 0], dt=0.5, steps=10)
    >>> assert orbit.position.shape == (11, 1, 3)
    """

    if TYPE_CHECKING:
        backend: str
        component_backends: tuple[str, ...]
        potential_quality: dict[str, Any]
        in_sample_bounds: np.ndarray
        time: SimArray
        dt: SimArray
        position: SimArray
        velocity: SimArray
        energy: SimArray
        jacobi: SimArray
        angular_momentum: SimArray
        invariant_error: SimArray
        relative_error: np.ndarray
        max_absolute_error: SimArray
        max_relative_error: np.ndarray
        pattern_speed: SimArray
        phase: SimArray
        method: str
        invariant: str
        steps: int
        stride: int
        force_evaluations: int
        accepted_dt: SimArray
        rtol: float
        atol: float

    def frequency_map(self, **options: Any) -> FrequencyMap:
        """Measure the trajectory ensemble with the frame and window options of frequency_map."""
        return frequency_map(self, **options)

    def in_frame(self, frame: str = "rotating", *, bar_angle: Any = 0.0) -> tuple[SimArray, SimArray]:
        """Return positions and physical velocities in the inertial or rotating frame.

        Supply the bar angle in radians in the fitted field's axes to align
        its major axis with x. Subtract Omega cross r from the inertial velocity
        before applying the same rotation as for the position.
        """
        offset = scalar_in_units(bar_angle, "rad", "bar_angle")
        if frame == "inertial":
            if offset:
                raise ValueError("bar_angle applies only to rotating axes.")
            return self["position"], self["velocity"]
        if frame != "rotating":
            raise ValueError("frame must be inertial or rotating.")
        return _orbits.rotating_frame(
            vectors(self["position"], "kpc", "position"),
            vectors(self["velocity"], SPEED, "velocity"),
            physical(self["time"], TIME, "time"),
            scalar_in_units(self["pattern_speed"], FREQUENCY, "pattern_speed"),
            scalar_in_units(self["phase"], "rad", "phase") + offset,
        )


def phase_points(position: Any, velocity: Any, *, allow_empty: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Read the same detached physical phase points for integration and orbital diagnostics."""
    if velocity is None:
        if not isinstance(position, SimSnap):
            raise ValueError("Supply a tracer snapshot or both position and velocity.")
        position, velocity = position["pos"], position["vel"]
        if not units.has_unit(position) or not units.has_unit(velocity):
            raise ValueError("Tracer pos and vel require physical or convertible units.")
    return _orbits.initial(position, velocity, allow_empty=allow_empty)


def integrate_orbit(
    potential: Any,
    position: Any,
    velocity: Any = None,
    *,
    dt: Any,
    steps: int,
    method: str = "leapfrog",
    pattern_speed: Any = 0.0,
    phase: Any = 0.0,
    start: Any = 0.0,
    stride: int = 1,
    rtol: float | None = None,
    atol: float | None = None,
) -> OrbitTrack:
    """Integrate one test particle or an ensemble with uniform output times.

    Parameters
    ----------
    potential : PotentialModel or callable
        Static field in its own axes. A callable accepts Cartesian positions
        (N, 3) in kpc and returns potential (N,) in (km/s)² and acceleration
        (N, 3) in (km/s)²/kpc. It must leave its input unchanged.
    position : snapshot or array-like
        Centred tracers with pos and vel, or inertial positions (3,) or
        (N, 3) in kpc at start.
    velocity : array-like, optional
        Matching inertial velocities in km/s. Omit for a snapshot selection.
    dt : time
        Signed nonzero timestep in Myr. A negative value integrates backwards.
    steps : int
        Positive number of integration steps.
    method : {"leapfrog", "yoshida4", "dop853"}, default "leapfrog"
        Kick-drift-kick, its symmetric fourth-order composition or adaptive
        eighth-order integration with maximum internal step abs(dt).
    pattern_speed : frequency, default 0
        Constant counterclockwise angular velocity about +z in km/s/kpc.
    phase : angle, default 0
        Orientation of the field's x axis at time zero in radians.
    start : time, default 0
        Initial epoch in Myr. Preserve it when restarting a rotating field.
    stride : int, default 1
        Keep every stride-th step, with stride a positive divisor of steps.
    rtol, atol : float, optional
        Adaptive relative and absolute local tolerances, default 1e-9 and
        1e-11 for dop853. Absolute values apply numerically in kpc and km/s.

    Returns
    -------
    OrbitTrack
        Uniform inertial samples of shape (steps/stride + 1, N, 3) with clocks,
        energies, specific angular momenta and invariant errors.

    See Also
    --------
    OrbitIntegration : Consume a measured potential in a calculator graph.
    fit_potential : Reconstruct the field from a snapshot.

    Notes
    -----
    Advance inertial coordinates under Phi(R(-phase-pattern_speed*t) x).
    A single rigid rotation applies to the whole field. The conserved quantity
    is the Jacobi integral for nonzero pattern speed. Angular momentum can change.
    The fourth-order scheme includes a negative substep. Check convergence by
    reducing dt and resolve the fastest oscillation in the saved samples.
    Adaptive integration uses one error norm across the ensemble. It records
    internal steps and interpolates to the requested output grid.

    Examples
    --------
    >>> from pynbodyext.properties import integrate_orbit
    >>> def field(q):
    ...     return 0.5 * (q * q).sum(axis=1), -q
    >>> result = integrate_orbit(field, [1, 0, 0], [0, 1, 0], dt=1, steps=100)
    >>> assert result.max_relative_error[0] < 1e-10
    """
    config = _orbits.settings(dt, steps, stride, method, pattern_speed, phase, start)
    accuracy = _orbits.tolerances(method, rtol, atol)
    delta, count, skip, omega, angle, _ = config
    q, v = phase_points(position, velocity, allow_empty=False)
    field = PreparedOrbitField(potential)
    summary = field.potential_quality
    bounds = None if summary is None else summary["sample_bounds_kpc"]
    data = _orbits.advance(field.evaluate, q, v, method, *config, accuracy, sample_bounds=bounds)
    if summary is not None:
        data["potential_quality"] = summary.copy()
    for name, unit in (
        ("time", TIME),
        ("position", "kpc"),
        ("velocity", SPEED),
        ("energy", ENERGY),
        ("jacobi", ENERGY),
        ("angular_momentum", MOMENTUM),
        ("invariant_error", ENERGY),
        ("max_absolute_error", ENERGY),
    ):
        data[name] = SimArray(data[name], unit)
    return OrbitTrack(
        **data,
        backend=field.backend,
        component_backends=field.component_backends,
        dt=SimArray(delta, TIME),
        steps=count,
        stride=skip,
        method=method,
        pattern_speed=SimArray(omega, FREQUENCY),
        phase=SimArray(angle, "rad"),
        invariant="jacobi" if omega else "energy",
    )
