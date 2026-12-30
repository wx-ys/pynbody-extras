"""Internal energy budget of an isolated particle selection."""

from typing import Any, Literal

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from pynbodyext.calculate.nodes.properties import PropertyBase
from pynbodyext.calculate.params.fields import Param
from pynbodyext.extensions.properties._gravity import _ENERGY, _self_potential, _specific_potential, _thermal_energy
from pynbodyext.filters.filt import ValueLike
from pynbodyext.kernels.gravity_options import check_order
from pynbodyext.util._integers import is_integer
from pynbodyext.util._particle_fields import _physical, _real_scalar, gas_scalar

__all__ = ["SelfBinding", "IterativeUnbinding"]


@PropertyBase.dataclass
class SelfBinding(PropertyBase[dict[str, SimArray | bool]]):
    """Measure the isolated energy budget of the current selection.

    Parameters
    ----------
    method : {"tree", "direct", "fmm"}
        Isolated tree, pair summation or symmetric fast multipoles.
    theta : float, default 0.5
        Tree or FMM opening angle. Zero gives direct interactions. The maximum
        1/sqrt(3) ensures nodes containing the target are opened.
    softening : float, unit-like or calculator, default 0
        Uniform nonnegative softening length. Numbers use position units.
        Zero requests Newtonian gravity and requires distinct massive particles.
    kernel : {"plummer", "spline"}
        Softening kernel used when the length is positive.
    thermal_field : str or None
        Optional stored gas specific internal energy, e.g. "u". Omit to
        exclude thermal energy. A selection without gas contributes zero.
    multipole_order : int, default 3
        Derivative order for the tree (0–5) or FMM (2–5).
    leaf_capacity : int, default 8
        Requested number of particles per leaf.
    threads : int, default 0
        Gravity threads. Zero lets the solver choose.

    Returns
    -------
    dict
        ``.run(sim).value`` returns scalar energies in Msol km²/s² under "potential", "kinetic", "thermal"
        and "total". The "is_bound" flag is true for a strictly negative total.

    See Also
    --------
    IterativeUnbinding : Remove particles by individual specific energy.

    Notes
    -----
    The selected particles supply all gravity and define the mass-weighted
    rest frame. External potentials, periodic images and Hubble expansion
    are excluded. Prepare the coordinates and velocities before measurement.
    The sign describes the ensemble as a whole. A near-zero tree estimate
    should be checked by direct summation. The selection must have positive
    total mass. Gravity requires the compiled pynbodyext._native extension.

    Examples
    --------
    With the gravity extension, measure distinct moving stars with positive masses.

    >>> from pynbodyext.properties import SelfBinding
    >>> energy = SelfBinding(method="direct")(stars)
    >>> assert energy["potential"] < 0 and energy["kinetic"] > 0
    """

    signature_name = "pynbodyext.properties.SelfBinding"
    signature_version = 1

    method: Literal["tree", "direct", "fmm"] = "tree"
    theta: float = 0.5
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos")
    kernel: Literal["plummer", "spline"] = "plummer"
    thermal_field: str | None = None
    threads: int = 0
    multipole_order: int = Param.static(default=3, kw_only=True)
    leaf_capacity: int = Param.static(default=8, kw_only=True)

    def __post_init__(self) -> None:
        check_order(self.method, self.multipole_order, isolated=True)
        if not is_integer(self.leaf_capacity, 1):
            raise ValueError("leaf_capacity must be a positive integer.")
        if self.kernel not in ("plummer", "spline"):
            raise ValueError("kernel must be 'plummer' or 'spline'.")
        if not _real_scalar(self.theta) or not 0 <= self.theta <= 1 / np.sqrt(3):
            raise ValueError("theta must be between 0 and 1/sqrt(3).")
        if not is_integer(self.threads, 0):
            raise ValueError("threads must be a nonnegative integer.")
        if self.thermal_field is not None and (
            not isinstance(self.thermal_field, str) or not self.thermal_field.strip()
        ):
            raise ValueError("thermal_field must be a nonempty gas field name.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, SimArray | bool]:
        """Test self-binding from the selection's internal kinetic, gravitational and optional thermal energies."""
        if not len(sim):
            raise ValueError("Cannot measure self-binding of an empty selection.")
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative scalar length.")
        mass = _physical(sim, "mass", "Msol")
        if mass.shape != (len(sim),) or np.any(mass < 0):
            raise ValueError("Each particle must have one nonnegative mass.")
        total_mass = mass.sum()
        if not 0 < total_mass < np.inf:
            raise ValueError("SelfBinding requires finite positive total mass.")

        # Subtract a common velocity before summing to retain small offsets.
        velocity = _physical(sim, "vel", "km s^-1")
        velocity -= velocity[mass.argmax()]
        velocity -= np.einsum("i,ij->j", mass, velocity) / total_mass
        kinetic = 0.5 * float(np.einsum("i,ij,ij->", mass, velocity, velocity))
        thermal = _thermal_energy(sim, params.thermal_field)
        potential = _self_potential(sim, mass, float(params.softening), params)
        total = potential + kinetic + thermal
        if not np.isfinite(total):
            raise ValueError("SelfBinding requires finite energies.")
        return {
            "potential": SimArray(potential, _ENERGY),
            "kinetic": SimArray(kinetic, _ENERGY),
            "thermal": SimArray(thermal, _ENERGY),
            "total": SimArray(total, _ENERGY),
            "is_bound": total < 0.0,
        }


@PropertyBase.dataclass
class IterativeUnbinding(PropertyBase[dict[str, Any]]):
    """Remove particles with nonnegative specific energy simultaneously.

    Parameters
    ----------
    method : {"tree", "direct", "fmm"}, default tree
        Rebuild isolated tree, direct or fast multipole gravity on the surviving particles.
    theta : float, default 0.5
        Tree opening parameter, at most 1/sqrt(3).
    softening : length or calculator, default 0.0
        Uniform length in position units. Zero requires distinct massive particles.
    kernel : {"plummer", "spline"}, default plummer
        Gravity kernel for positive softening.
    thermal_field : str, optional
        Stored gas specific internal energy field.
    multipole_order : int, default 3
        Derivative order for the tree (0–5) or FMM (2–5).
    leaf_capacity : int, default 8
        Requested number of particles per leaf.
    threads : int, default 0
        Gravity worker count. Zero allows automatic selection.
    max_iterations : int, keyword-only, default 100
        Maximum passes before reporting incomplete convergence.

    Returns
    -------
    dict
        ``.run(sim).value`` contains bound and removed_at per input row, last
        specific_energy in km²/s² and scalar iterations and converged.

    See Also
    --------
    SelfBinding : Check the energy of the full input ensemble.

    Notes
    -----
    Each pass recomputes the mass-weighted bulk velocity and isolated
    self-potential from retained particles. Each particle contributes its
    full potential plus half the squared relative speed and, optionally,
    a supplied gas specific internal energy. Gravity, softening and frame
    conventions match SelfBinding. Include neither external potentials nor
    periodic images. Prepare a contiguous physical system before measuring.

    Results follow the input order. bound is the current membership mask.
    specific_energy in km²/s² records the last test for each particle,
    including its removal pass if ejected. removed_at is one-based, zero
    for survivors, -1 for ignored zero-mass tracers (NaN energy). iterations
    counts passes. Only converged results reached an unchanged set or lost
    all members. Removed members never re-enter. Check marginal tree results
    by direct summation. Requires the compiled gravity solver.

    Examples
    --------
    With the gravity extension, use four moving stars with distinct positions.

    >>> from pynbodyext.properties import IterativeUnbinding
    >>> out = IterativeUnbinding(method="direct")(stars)
    >>> assert out["converged"] and out["iterations"] <= 4
    """

    signature_name = "pynbodyext.properties.IterativeUnbinding"
    signature_version = 1

    method: Literal["tree", "direct", "fmm"] = "tree"
    theta: float = 0.5
    softening: Param[ValueLike] = Param(default=0.0, field_name="pos")
    kernel: Literal["plummer", "spline"] = "plummer"
    thermal_field: str | None = None
    threads: int = 0
    multipole_order: int = Param.static(default=3, kw_only=True)
    leaf_capacity: int = Param.static(default=8, kw_only=True)
    max_iterations: int = Param.static(default=100, kw_only=True)

    def __post_init__(self) -> None:
        SelfBinding(
            method=self.method,
            theta=self.theta,
            kernel=self.kernel,
            thermal_field=self.thermal_field,
            threads=self.threads,
            multipole_order=self.multipole_order,
            leaf_capacity=self.leaf_capacity,
        )
        if not is_integer(self.max_iterations, 1):
            raise ValueError("max_iterations must be a positive integer.")

    def calculate(self, sim: SimSnap, params: Any = None) -> dict[str, Any]:
        """Iteratively remove all particles with nonnegative specific energy from the current bound candidate."""
        if not _real_scalar(params.softening) or not 0 <= params.softening < np.inf:
            raise ValueError("softening must be a finite nonnegative scalar length.")
        mass = gas_scalar(sim, "mass", "Msol")
        if not 0 < mass.sum() < np.inf:
            raise ValueError("The candidate must have finite positive total mass.")
        velocity = _physical(sim, "vel", "km s^-1")
        thermal = np.zeros(len(sim))
        if params.thermal_field is not None and len(sim.gas):
            gas = sim.gas
            thermal[gas.get_index_list(sim)] = gas_scalar(gas, params.thermal_field, "km^2 s^-2")
        energy = np.full(len(sim), np.nan)
        bound = mass > 0
        removed = np.where(bound, 0, -1)
        converged = False
        for iteration in range(1, params.max_iterations + 1):
            index = np.flatnonzero(bound)
            weights = mass[index]
            dv = velocity[index]
            dv -= dv[weights.argmax()]
            dv -= np.average(dv, axis=0, weights=weights)
            potential = _specific_potential(sim[index], float(params.softening), params)
            specific = potential + 0.5 * np.einsum("ij,ij->i", dv, dv) + thermal[index]
            if not np.isfinite(specific).all():
                raise ValueError("Particle specific energies must be finite.")
            energy[index] = specific
            eject = index[specific >= 0]
            bound[eject] = False
            removed[eject] = iteration
            if not eject.size or not bound.any():
                converged = True
                break
        return {
            "bound": bound,
            "specific_energy": SimArray(energy, "km^2 s^-2"),
            "removed_at": removed,
            "iterations": iteration,
            "converged": converged,
            "bound_mass": SimArray(mass[bound].sum(), "Msol"),
        }
