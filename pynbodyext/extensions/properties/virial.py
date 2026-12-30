"""Live particle tensor virial analysis using the torque solver's force selections."""

from collections.abc import Iterator
from typing import Any

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.analysis.gas_virial import eulerian_virial
from pynbodyext.analysis.virial import VirialResult, reduce_virial
from pynbodyext.calculate.nodes.base import CalculatorBase
from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.calculate.store.measurements import Measurement
from pynbodyext.extensions._shared.magnetism import _GAUSS, _vector
from pynbodyext.kernels.orbit_units import ACCELERATION
from pynbodyext.kernels.virial import ENERGY, PRESSURE, moment, observer
from pynbodyext.util.arrays import scalar_in_units

from ._thermochemistry import stored_gas_scalar
from ._torque import Selection, _GravityBase, target_velocity, tracking

__all__ = ["TensorVirial", "GasVirial"]


def _common_axes(node: Any) -> None:
    if isinstance(node, CalculatorBase) and node.scope.transforms:
        raise ValueError("Apply transforms to the measurement so all groups share one frame.")


@PropertyBase.dataclass
class TensorVirial(_GravityBase[VirialResult]):
    """Measure the tensor virial balance of a particle selection by gravitating source.

    Supply physical or convertible pos, vel and mass. The default uses the
    target mass centre and bulk velocity. Particle gravity uses the existing
    native solver. Only the target selector limits receivers independently
    of sources. An outer filter affects both.

    Parameters
    ----------
    sources : mapping or sequence, optional
        Family names, or labels mapped to families, "all", masks, filters,
        PotentialModel values or potential calculators. Default splits
        the active view into families. Particle sources must be disjoint.
    target : selector, default "all"
        Family, Boolean mask or filter on the same active view. May overlap
        a source. A positive total target mass is required.
    id_field : str, optional
        Retain unique target IDs and masses for a fixed-cohort history.
    frame : {"com", "inertial", "translating", "rotating"}, default "com"
        Target mass centre with parallel axes, inertial observer, accelerating
        translation or rotating observer. Input velocities must be physical.
    center : array-like or calculator, default (0, 0, 0)
        Chart origin in kpc. The com observer recentres after unwrapping.
        A potential model always receives the original input positions.
    frame_velocity, frame_acceleration : array-like or calculator, optional
        Origin velocity in km/s and acceleration in (km/s)²/kpc. Default
        zero outside com. A translating frame requires its acceleration.
    omega, omega_dot : array-like or calculator, optional
        Angular velocity in km/s/kpc and derivative in (km/s/kpc)². Only
        the rotating frame accepts these and requires omega.
    axis : array-like or calculator, default (0, 0, 1)
        Nonzero direction for quadratic projections. Does not align particles.
    independent_sources : bool, default False
        Confirm independent mass contributions before adding a smooth model
        to other sources. Cannot override a particle overlap.
    softening : length, field, mapping, array-like or calculator, default 0
        One length in kpc, a length per family or per active particle.
        Use the maximum of the pair and full support lengths for splines.
    kernel : {"plummer", "spline"}, default "plummer"
        Particle force law. Zero softening requests Newtonian interactions.
    method : str, default "tree"
        Particle solver. Use direct, tree or fmm in a local chart. Ewald,
        tree_ewald, fmm_ewald, pm, p3m, treepm and fmmpm require an
        explicit periodic box. Fitted models retain their own law.
    theta : float, default 0.5
        Finite nonnegative opening angle, capped at one. Zero opens all cells.
    leaf_capacity : int, default 8
        Requested number of particles per tree leaf.
    multipole_order : int, default 3
        Far-field order from 0 to 5. FMM and screened walks require at least 2.
    box_size : length or calculator, optional
        Cubic period in kpc. Use the nearest image for the lever arm.
        Direct, tree and fmm require a compact common chart. A periodic
        solver can use sources across the box if the receivers are compact.
    mesh : int, default 64
        Cells per side for mesh methods.
    assignment : str, default "tsc"
        Matched deposition and sampling with ngp, cic, tsc or pcs.
    interlace : bool, default False
        Average the mesh solution over two half-cell offsets.
    split_scale : length or calculator, optional
        Gaussian split length in kpc. Omit to use the solver default.
    threads : int, default 0
        Gravity worker count. Zero uses available workers.
    check : int, default 0
        Check at most this many targets against direct particle sums
        or a converged Ewald sum for periodic gravity.

    Returns
    -------
    VirialResult
        Both calc(sim) and calc.run(sim).value give symmetric (3, 3)
        tensors, per-source W in (source, 3, 3) order, principal axes,
        projections, traces, force checks and physical observer data.

    See Also
    --------
    VirialFromTorque : Reuse the acceleration in a tracked torque result.
    SelfBinding : Compute isolated potential energy.

    Notes
    -----
    I is the second mass moment. In a nonrotating mass-centre frame the
    residual is 2K + ΣW and equals half the second derivative of I for
    fixed masses subject to exactly those forces. The trace can vanish
    for a rotating bar. Gas stresses and aperture transport need separate
    terms. The live reduction retains a single source field at a time.

    Examples
    --------
    With a snapshot sim containing massive stars and the native solver,

    >>> from pynbodyext.properties import TensorVirial
    >>> r = TensorVirial(target="star", softening="100 pc")(sim)
    >>> assert r.W.shape == (len(r.sources), 3, 3)
    """

    signature_name = "pynbodyext.properties.TensorVirial"
    signature_version = 2

    target: Param[Any] = Param(default="all", kw_only=True)
    id_field: str | None = Param.static(default=None, kw_only=True)
    frame: str = Param.static(default="com", kw_only=True)
    frame_velocity: Param[Any] = Param(default=None, kw_only=True)
    frame_acceleration: Param[Any] = Param(default=None, kw_only=True)
    omega: Param[Any] = Param(default=None, kw_only=True)
    omega_dot: Param[Any] = Param(default=None, kw_only=True)
    independent_sources: bool = Param.static(default=False, kw_only=True)
    check: int = Param.static(default=0, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.id_field is not None and (not isinstance(self.id_field, str) or not self.id_field.strip()):
            raise ValueError("id_field must name an integer field.")
        _common_axes(self.target)

    def calculate(self, sim: SimSnap, params: Any = None) -> VirialResult:
        """Stream source accelerations over one common selection and reduce its moments."""
        motion = observer(
            self.frame,
            params.frame_velocity,
            params.frame_acceleration,
            params.omega,
            params.omega_dot,
            sim.conversion_context(),
        )
        return _measure(
            sim, Selection(sim, params, matrix=False), self.id_field, self.frame, self.independent_sources, motion
        )


def _measure(
    sim: SimSnap,
    data: Selection,
    id_field: str | None,
    frame: str,
    independent_sources: bool,
    motion: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> VirialResult:
    """Use exactly the same sources, acceleration checks and moment definitions for gas."""
    if id_field is not None:
        ids, velocity = tracking(sim, data.rows, id_field)
    else:
        ids, velocity = None, target_velocity(sim, data.rows)
    overlap = np.empty(len(data.sources), dtype=int)

    def fields() -> Iterator[np.ndarray]:
        for j, name in enumerate(data.sources):
            field, counts = data.acceleration(name)
            overlap[j] = counts[0]
            yield field

    gravity = {k: v for k, v in data.info.items() if k not in ("axis", "center", "target_overlap")}
    return reduce_virial(
        data.r,
        velocity,
        data.m,
        fields(),
        center=data.center,
        axis=data.axis,
        gravity=dict(gravity, overlap=overlap),
        ids=ids,
        id_field=id_field,
        frame=frame,
        independent_sources=independent_sources,
        motion=motion,
    )


@PropertyBase.dataclass
class GasVirial(_GravityBase[Measurement]):
    """Measure gas support and transport inside a fixed physical control volume.

    Parameters
    ----------
    sources : mapping or sequence, optional
        Disjoint gravitational sources as for TensorVirial. Default splits
        the full active view by family.
    target : selector, default "gas"
        Select just the gas cells within the control volume. This does not
        restrict sources. Use the same selection geometry as the boundary.
    boundary : measurement or calculator, optional
        virial_surface measurement, or a VirialSurface on shared grids.
        Leave unset to keep only volume and gravitational terms.
    pressure_field : str, optional
        Stored thermal pressure. Defaults to p unless internal_energy_field
        is supplied. Never use pressure including resolved magnetic stress.
    internal_energy_field : str, optional
        Choose a stored specific internal energy instead of pressure.
    gamma : float, default 5/3
        Ideal gas index for the internal energy option.
    magnetic_field : str, default "B"
        Stored Gaussian field for magnetized gas.
    magnetic_unit : str, optional
        Explicit scale G, mG, uG, nG or T for a raw magnetic vector.
    magnetized : bool, default True
        Include magnetic stress. Set False for a nonmagnetic fluid.
    feedback_field : str, optional
        Stored xyz acceleration due only to additional body forces.
        Exclude gravity, pressure and magnetic forces.
    no_feedback, mass_conserved : bool, default False
        Confirm no additional body forces and a source-free continuity
        equation independently. Unknown inputs leave a partial budget.
    center, axis : array-like or calculator, optional
        Fixed physical origin in kpc and projection direction. Defaults
        are zero and +z. Use unwrapped positions in the same inertial axes.
    independent_sources : bool, default False
        Confirm disjoint matter for smooth models mixed with other sources.
    softening, kernel, method, theta, leaf_capacity, multipole_order, threads, check : optional
        Same force law and accuracy settings as TensorVirial. Use
        direct, tree or fmm on the unwrapped particle coordinates.
    mesh, assignment, interlace, split_scale : optional
        Leave at their defaults. A fixed volume does not use periodic gravity.
    box_size : None
        Periodic images must be resolved before selecting the fixed region.

    Returns
    -------
    Measurement
        Both calc(sim) and calc.run(sim).value give particles with the
        source-resolved moments, signed terms, partial_rhs, boundary,
        volume_ratio, I, I_dot and missing reasons.

    See Also
    --------
    eulerian_virial : Assemble detached measurements.
    eulerian_history : Differentiate the inertia flux for a fixed region.

    Notes
    -----
    A cell volume is mass divided by its stored positive density rho.
    The internal energy option integrates pressure as (gamma - 1) sum(m u).
    This includes any effective pressure in the supplied equation of state.
    Density and pressure derivations cached by the reader are ignored.
    A single measurement cannot provide the time derivative of the flux.

    Examples
    --------
    Select a gas-only receiver set in a simulation with gravity sources,

    >>> from pynbodyext.properties import GasVirial
    >>> result = GasVirial(internal_energy_field="u")(sim)
    >>> assert "flux_derivative" in result.missing
    """

    signature_name = "pynbodyext.properties.GasVirial"
    signature_version = 2

    target: Param[Any] = Param(default="gas", kw_only=True)
    boundary: Param[Any] = Param(default=None, kw_only=True)
    pressure_field: str | None = Param.static(default=None, kw_only=True)
    internal_energy_field: str | None = Param.static(default=None, kw_only=True)
    gamma: float = Param.static(default=5 / 3, kw_only=True)
    magnetic_field: str = Param.static(default="B", kw_only=True)
    magnetic_unit: str | None = Param.static(default=None, kw_only=True)
    magnetized: bool = Param.static(default=True, kw_only=True)
    feedback_field: str | None = Param.static(default=None, kw_only=True)
    no_feedback: bool = Param.static(default=False, kw_only=True)
    mass_conserved: bool = Param.static(default=False, kw_only=True)
    independent_sources: bool = Param.static(default=False, kw_only=True)
    check: int = Param.static(default=0, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        period: Any = self.box_size
        if period is not None:
            raise ValueError("Unwrap positions before selecting a fixed volume.")
        _common_axes(self.target)
        _common_axes(self.boundary)
        if self.internal_energy_field is not None and self.pressure_field is not None:
            raise ValueError("Choose pressure or internal energy to avoid double counting.")
        if self.feedback_field is not None and self.no_feedback:
            raise ValueError("An additional force contradicts no_feedback.")
        if not 1 < scalar_in_units(self.gamma, None, "gamma") < np.inf:
            raise ValueError("gamma must be finite and greater than one.")
        for field in (self.pressure_field, self.internal_energy_field, self.magnetic_field, self.feedback_field):
            if field is not None and (not isinstance(field, str) or not field.strip()):
                raise ValueError("Choose nonempty input field names.")

    def calculate(self, sim: SimSnap, params: Any = None) -> Measurement:
        """Read aligned, supplied gas fields only on the selected receiver cells."""
        data = Selection(sim, params, matrix=False)
        gas = sim[data.rows].gas
        if len(gas) != len(data.rows):
            raise ValueError("A GasVirial target must contain only gas.")
        base = _measure(
            sim, data, None, "inertial", self.independent_sources, observer("inertial", None, None, None, None)
        )
        rho = stored_gas_scalar(gas, "rho", "Msol kpc^-3", positive=True)
        volume = None if rho is None else SimArray(data.m / rho, "kpc^3")
        pressure = integral = magnetic = feedback = None
        if self.internal_energy_field is None:
            values = stored_gas_scalar(gas, self.pressure_field or "p", PRESSURE)
            if values is not None:
                pressure = SimArray(values, PRESSURE)
        else:
            u = stored_gas_scalar(gas, self.internal_energy_field, "km^2 s^-2")
            if u is not None:
                integral = SimArray((self.gamma - 1) * (data.m @ u), ENERGY)
        if self.magnetized:
            try:
                b = _vector(gas, self.magnetic_field, _GAUSS, magnetic_unit=self.magnetic_unit)
            except KeyError:
                pass
            else:
                magnetic = SimArray(b, _GAUSS)
        if self.feedback_field is not None:
            try:
                a = _vector(gas, self.feedback_field, ACCELERATION)
            except KeyError:
                pass
            else:
                feedback = SimArray(moment(data.r, a, data.m), ENERGY)
        result = eulerian_virial(
            base,
            volume=volume,
            pressure=pressure,
            integrated_pressure=integral,
            magnetic_field=magnetic,
            boundary=params.boundary,
            feedback=feedback,
            no_feedback=self.no_feedback,
            mass_conserved=self.mass_conserved,
            magnetized=self.magnetized,
        )
        result["fields"] = {
            "pressure": (self.pressure_field or "p") if self.internal_energy_field is None else None,
            "internal_energy": self.internal_energy_field,
            "gamma": self.gamma if self.internal_energy_field else None,
            "magnetic": self.magnetic_field if self.magnetized else None,
            "feedback": self.feedback_field,
        }
        return result
